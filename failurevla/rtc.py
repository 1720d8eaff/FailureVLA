"""Real-Time Chunking (RTC) for flow-matching action policies.

实现依据 Black, Galliker, Levine, "Real-Time Execution of Action Chunking Flow
Policies" (arXiv:2506.07339) 的式 (2)–(5) 与 Algorithm 1，并加入一个扩展：
检测到失败或目标变化时，降低尚未执行动作的软引导权重并提前重规划。

约定：tau=0 为噪声，tau=1 为动作，A_{tau+dt} = A_tau + dt * v。
LeRobot / SmolVLA 的时间方向相反，用 from_noise_time_velocity 转换。
本模块只产生动作，不直接控制机器人；限位、碰撞检查与急停由调用方负责。
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math

import torch


def rtc_weights(horizon, delay, overlap, soft_scale=1.0):
    """式 (5) 的软掩码。overlap = H - s，是新旧动作块重叠的步数。

    前 delay 步在推理期间必然执行，权重恒为 1；其后按指数衰减到 0。
    soft_scale 只缩放可以改变的那一段，不影响已经承诺执行的前缀。
    """
    if horizon < 1 or not 0 <= overlap <= horizon or not 0 <= delay <= overlap:
        raise ValueError('need 0 <= delay <= overlap <= horizon')
    if not 0 <= soft_scale <= 1:
        raise ValueError('soft_scale must be in [0, 1]')
    weights = torch.zeros(horizon)
    weights[:delay] = 1.0
    for i in range(delay, overlap):
        c = (overlap - i) / (overlap - delay + 1)
        weights[i] = soft_scale * c * math.expm1(c) / (math.e - 1)
    return weights


def guidance_weight(tau, beta):
    """min(beta, (1 - tau) / (tau * r^2))，r^2 见式 (4)。"""
    if tau <= 0:
        return float(beta)
    return min(float(beta), (tau ** 2 + (1 - tau) ** 2) / (tau * (1 - tau)))


def from_noise_time_velocity(velocity):
    """把 t=1 为噪声、t=0 为动作的速度场（LeRobot / SmolVLA）转成本模块约定。"""
    return lambda x, tau: -velocity(x, 1.0 - tau)


def sample_chunk(velocity, noise, previous=None, delay=0, steps=5, beta=5.0, soft_scale=1.0):
    """用 RTC 引导采样一个动作块。

    velocity(x, tau): x 形状 [B, H, D]，返回同形状速度，须对 x 可导。
    previous: 上一动作块尚未执行的部分 [B, L, d]，与 x 处于同一归一化空间；
        L 即重叠步数。d < D 时（策略对动作维做了填充），多出的维度不引导。
    previous 为 None 时退化为普通 Euler 采样。
    velocity 用到的观测特征请在 no_grad 下计算；inference_mode 产生的张量不能参与求导。
    """
    if noise.ndim != 3 or steps < 1 or beta < 0:
        raise ValueError('noise must be [B, H, D], steps >= 1 and beta >= 0')
    batch, horizon, dim = noise.shape
    target = mask = None
    if previous is not None:
        if previous.ndim != 3 or previous.shape[0] != batch or previous.shape[1] > horizon or previous.shape[2] > dim:
            raise ValueError('previous must be [B, L <= H, d <= D]')
        overlap, used = previous.shape[1:]
        target = torch.zeros_like(noise)
        target[:, :overlap, :used] = previous
        mask = torch.zeros_like(noise)
        mask[:, :, :used] = rtc_weights(horizon, delay, overlap, soft_scale).to(noise)[None, :, None]

    x = noise.detach().clone()
    for k in range(steps):
        tau = k / steps
        if target is None:
            with torch.no_grad():
                v = velocity(x, tau)
        else:
            # 需要对 x 求向量-雅可比积，因此临时退出 inference_mode。
            with torch.inference_mode(False), torch.enable_grad():
                leaf = x.detach().clone().requires_grad_(True)
                v = velocity(leaf, tau)
                final = leaf + (1 - tau) * v
                error = (target - final.detach()) * mask
                grad, = torch.autograd.grad(final, leaf, grad_outputs=error)
            v = v.detach() + guidance_weight(tau, beta) * grad
        x = x + v / steps
    if not torch.isfinite(x).all():
        raise ValueError('non-finite action chunk')
    return x


def soft_scale_from_failure(decision, probability):
    """正常执行保持强引导；需要恢复或重规划时，失败概率越高引导越弱。"""
    if not 0 <= probability <= 1:
        raise ValueError('invalid probability')
    return 1.0 if decision == 'continue' else 1.0 - float(probability)


class RTCController:
    """Algorithm 1 的执行循环：每个控制周期调用一次 tick，推理在后台线程进行。

    predict(observation, previous, delay, soft_scale) 返回长度为 horizon 的动作序列；
    previous 是旧动作块尚未执行的部分（首次为 None）。延迟以控制周期计，
    取最近若干次实测延迟的最大值作为下一次的估计。
    """
    def __init__(self, predict, horizon, min_execution, initial_delay=0, delay_window=10, submit=None):
        if not 1 <= min_execution < horizon or not 0 <= initial_delay <= horizon or delay_window < 1:
            raise ValueError('invalid RTC timing configuration')
        self.predict, self.horizon, self.min_execution = predict, horizon, min_execution
        self.delays = deque([initial_delay], maxlen=delay_window)
        self._pool = None if submit else ThreadPoolExecutor(max_workers=1)
        self._submit = submit or self._pool.submit
        self._chunk, self._index = None, 0
        self._pending = None            # (future, 推理开始时的索引)
        self._elapsed = 0               # 本次推理开始后经过的控制周期
        self._replan_scale = None
        self.underruns = 0

    def request_replan(self, soft_scale):
        """不等满 min_execution，尽快重规划，并降低对旧动作的引导。"""
        if not 0 <= soft_scale <= 1:
            raise ValueError('soft_scale must be in [0, 1]')
        self._replan_scale = soft_scale

    def tick(self, observation):
        if self._chunk is None:
            self._chunk = self._checked(self.predict(observation, None, 0, 1.0))
        if self._pending is not None and self._pending[0].done():
            future, start = self._pending
            self._pending = None
            self._chunk = self._checked(future.result())
            self._index -= start        # 跳过推理期间已经执行的动作
            # 延迟按经过的周期计，动作用完、机器人停等的周期也算在内。
            self.delays.append(self._elapsed)
        due = self._index >= self.min_execution or self._replan_scale is not None
        if self._pending is None and due:
            previous = self._chunk[self._index:]
            scale = 1.0 if self._replan_scale is None else self._replan_scale
            self._replan_scale = None
            delay = min(max(self.delays), len(previous))
            self._pending = (self._submit(self.predict, observation, previous, delay, scale), self._index)
            self._elapsed = 0
        self._elapsed += 1
        if self._index >= self.horizon:
            self.underruns += 1         # 推理太慢，动作已用完；由调用方决定如何保持
            return None
        action = self._chunk[self._index]
        self._index += 1
        return action

    def _checked(self, chunk):
        if len(chunk) != self.horizon:
            raise ValueError('predict must return exactly horizon actions')
        return chunk

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
