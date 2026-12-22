"""RTC 的数值与时序测试。速度场为解析式，不涉及 SmolVLA 权重或真机。"""
from concurrent.futures import Future
import math
import unittest

import torch

from failurevla.rtc import (RTCController, from_noise_time_velocity, guidance_weight,
                            rtc_weights, sample_chunk, soft_scale_from_failure)

H, D, SIGMA = 16, 2, 0.1


def bimodal(x, tau):
    """整块动作取 +1 或 -1 两种走法的混合高斯，对应的精确速度场。"""
    var = (tau * SIGMA) ** 2 + (1 - tau) ** 2
    logit = 2 * tau * x.sum(dim=(1, 2), keepdim=True) / var
    mode = torch.tanh(logit / 2)
    mean = mode + tau * SIGMA ** 2 / var * (x - tau * mode)
    return (mean - x) / (1 - tau)


def noise(batch=64, seed=0):
    return torch.randn(batch, H, D, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


class WeightTests(unittest.TestCase):
    def test_soft_mask_matches_equation_5(self):
        w = rtc_weights(10, 2, 7)
        self.assertEqual(w[:2].tolist(), [1.0, 1.0])
        self.assertEqual(w[7:].tolist(), [0.0, 0.0, 0.0])
        c = 5 / 6
        self.assertAlmostEqual(float(w[2]), c * (math.exp(c) - 1) / (math.e - 1), places=6)
        self.assertTrue(bool((w[1:7] > w[2:8]).all()))

    def test_soft_scale_keeps_committed_prefix(self):
        w = rtc_weights(10, 3, 8, soft_scale=0.0)
        self.assertEqual(w.tolist(), [1.0] * 3 + [0.0] * 7)

    def test_invalid_overlap_rejected(self):
        with self.assertRaises(ValueError):
            rtc_weights(8, 5, 4)

    def test_guidance_weight_is_clipped(self):
        self.assertEqual(guidance_weight(0.0, 5), 5.0)
        self.assertAlmostEqual(guidance_weight(0.5, 5), 2.0)

    def test_failure_lowers_guidance(self):
        self.assertEqual(soft_scale_from_failure('continue', 0.9), 1.0)
        self.assertAlmostEqual(soft_scale_from_failure('replan', 0.8), 0.2)


class SamplingTests(unittest.TestCase):
    def test_without_previous_is_plain_euler(self):
        x = noise(4)
        expected = x.clone()
        for k in range(5):
            expected = expected + bimodal(expected, k / 5) / 5
        self.assertTrue(torch.allclose(sample_chunk(bimodal, x), expected))

    def test_new_chunk_keeps_the_previous_strategy(self):
        previous = torch.ones(512, 12, D, dtype=torch.float64)
        free = sample_chunk(bimodal, noise(512))
        guided = sample_chunk(bimodal, noise(512), previous, delay=3)
        # 不加引导时约一半换到另一种走法。引导只是近似，5 步时仍有少量会换，不要求为零。
        switched = lambda a: float((a.mean(dim=(1, 2)) < 0).double().mean())
        jump = lambda a: float((a[:, 3] - previous[:, 3]).abs().mean())
        self.assertGreater(switched(free), 0.4)
        self.assertLess(switched(guided), 0.15)
        self.assertLess(jump(guided), 0.3 * jump(free))

    def test_lowered_guidance_allows_changing_strategy(self):
        previous = torch.ones(64, 12, D, dtype=torch.float64)
        error = lambda scale: float((sample_chunk(bimodal, noise(), previous, delay=0, soft_scale=scale)[:, :12]
                                     - previous).abs().mean())
        self.assertLess(error(1.0), error(0.0))
        self.assertTrue(torch.allclose(sample_chunk(bimodal, noise(), previous, delay=0, soft_scale=0.0),
                                       sample_chunk(bimodal, noise())))

    def test_reversed_time_convention_is_equivalent(self):
        reversed_field = lambda x, t: -bimodal(x, 1.0 - t)
        a = sample_chunk(bimodal, noise(8), torch.ones(8, 10, D, dtype=torch.float64), delay=2)
        b = sample_chunk(from_noise_time_velocity(reversed_field), noise(8),
                         torch.ones(8, 10, D, dtype=torch.float64), delay=2)
        self.assertTrue(torch.allclose(a, b))

    def test_padded_action_dimensions_and_inference_mode(self):
        with torch.inference_mode():
            out = sample_chunk(bimodal, noise(8), torch.ones(8, 10, 1, dtype=torch.float64), delay=2)
        self.assertEqual(tuple(out.shape), (8, H, D))


class ManualWorker:
    """由测试决定推理何时完成，使延迟可控。"""
    def __init__(self):
        self.jobs = []

    def submit(self, fn, *args):
        future = Future()
        self.jobs.append((future, fn, args))
        return future

    def finish(self):
        future, fn, args = self.jobs.pop(0)
        future.set_result(fn(*args))


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.calls, self.worker = [], ManualWorker()

        def predict(observation, previous, delay, scale):
            self.calls.append((observation, None if previous is None else list(previous), delay, scale))
            return [observation + i for i in range(8)]      # 第 i 个动作对应时刻 observation + i
        self.controller = RTCController(predict, horizon=8, min_execution=3, initial_delay=1,
                                        submit=self.worker.submit)

    def test_actions_stay_time_aligned_across_swaps(self):
        executed, started = [], None
        for t in range(40):                    # 每次推理耗时 3 拍，满足 s + d <= H
            if started is not None and t - started == 3:
                self.worker.finish()
                started = None
            executed.append(self.controller.tick(t))
            if self.worker.jobs and started is None:
                started = t
        self.assertEqual(executed, list(range(40)))
        self.assertEqual(self.controller.underruns, 0)

    def test_previous_chunk_and_measured_delay_are_passed(self):
        for t in range(6):                     # 第 3 拍发起推理，第 6 拍取回，实测延迟 3
            self.controller.tick(t)
        self.worker.finish()
        self.assertEqual(self.calls[1], (3, [3, 4, 5, 6, 7], 1, 1.0))
        self.controller.tick(6)
        self.assertEqual(self.controller.delays[-1], 3)
        self.worker.finish()
        self.assertEqual(self.calls[2][2], 3)

    def test_failure_triggers_early_replan_with_weaker_guidance(self):
        self.controller.tick(0)
        self.controller.request_replan(0.2)
        self.controller.tick(1)
        self.assertEqual(len(self.worker.jobs), 1)
        self.worker.finish()
        self.assertEqual(self.calls[1][3], 0.2)

    def test_slow_inference_is_reported_not_hidden(self):
        executed = [self.controller.tick(t) for t in range(10)]
        self.assertEqual(executed[8:], [None, None])
        self.assertEqual(self.controller.underruns, 2)
        self.worker.finish()
        self.assertEqual(self.controller.tick(10), 8)       # 停等后从停下的位置继续
        self.assertEqual(self.controller.delays[-1], 7)     # 第 3 到第 10 拍，含停等的 2 拍


if __name__ == '__main__':
    unittest.main()
