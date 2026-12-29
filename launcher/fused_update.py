"""FP32 AdamW for dense LoRA gradients.

Keep torch's optimiser, param groups, step tensors and checkpoint format. The
upstream bundle still does finite checks, norm reduction, scheduling and EMA.
Only the successful dense clip + update path is fused. Do not retry a partially
issued GPU update. Probe and plan failures happen before any live mutation.
"""

import math

import torch
import triton
import triton.language as tl

BLOCK = 1024
STATE_KEYS = ("exp_avg", "exp_avg_sq", "step")


@triton.jit
def _advance(T, Factors, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    ptr = tl.load(T + 3 * n + i, i < n, 0).to(tl.pointer_type(tl.float32))
    step = tl.load(ptr, i < n, 0.0) + 1.0
    tl.store(ptr, step, i < n)
    tl.store(Factors + i, step, i < n)


@triton.jit
def _adam(T, G, F, Owner, Offsets, C, n, b1, b2, eps, lr, wd, B: tl.constexpr):
    pid = tl.program_id(0)
    i = tl.load(Owner + pid)
    offset = tl.load(Offsets + pid)
    p = tl.load(T + i).to(tl.pointer_type(tl.float32))
    m = tl.load(T + n + i).to(tl.pointer_type(tl.float32))
    v = tl.load(T + 2 * n + i).to(tl.pointer_type(tl.float32))
    grad = tl.load(G + i).to(tl.pointer_type(tl.float32))
    step = tl.div_rn(lr, 1.0 - tl.load(F + i))
    root = tl.sqrt_rn(1.0 - tl.load(F + n + i))
    coef = tl.load(C)
    j = offset + tl.arange(0, B)
    w = tl.load(p + j)
    g = tl.load(grad + j) * coef
    u = tl.load(m + j)
    s = tl.load(v + j)
    g2 = g * g
    u = tl.fma(b1, u, tl.fma(-b1, g, g))
    s = tl.fma(b2, s, tl.fma(-b2, g2, g2))
    den = tl.div_rn(tl.sqrt_rn(s), root) + eps
    w = tl.fma(-lr * wd, w, w) - tl.div_rn(step * u, den)
    tl.store(p + j, w)
    tl.store(m + j, u)
    tl.store(v + j, s)
    if coef != 1.0:
        tl.store(grad + j, g)


def compatible(opt):
    if type(opt) is not torch.optim.AdamW or len(opt.param_groups) != 1:
        return False
    g = opt.param_groups[0]
    return (
        bool(g["params"])
        and g["fused"]
        and not (
            any(
                g.get(k)
                for k in (
                    "amsgrad",
                    "maximize",
                    "capturable",
                    "differentiable",
                    "foreach",
                )
            )
            or getattr(opt, "grad_scale", None) is not None
            or getattr(opt, "found_inf", None) is not None
            or opt._optimizer_step_pre_hooks
            or opt._optimizer_step_post_hooks
        )
        and all(
            type(x) is float and math.isfinite(x)
            for x in (g["lr"], g["eps"], g["weight_decay"], *g["betas"])
        )
    )


class Plan:
    def __init__(self, opt):
        self.opt = opt
        self.group = opt.param_groups[0]
        self.ps = list(self.group["params"])
        self.n = len(self.ps)
        self.dev = self.ps[0].device
        self.sizes = [p.numel() for p in self.ps]
        self.beta = self.group["betas"]
        self.refs = self.addresses()
        self.lengths = self.sizes * 3 + [1] * self.n
        if (
            self.dev.type != "cuda"
            or not compatible(opt)
            or any(s <= 0 or s % BLOCK or s >= 2**31 for s in self.sizes)
            or not all(
                x.device == self.dev
                and x.dtype == torch.float32
                and x.is_contiguous()
                and x.numel() == num
                for x, num in zip(self.refs, self.lengths)
            )
        ):
            raise ValueError("AdamW layout")
        self.ptrs = [x.data_ptr() for x in self.refs]
        if len(set(self.ptrs)) != len(self.ptrs):
            raise ValueError("Shared AdamW state")
        self.table = torch.tensor(self.ptrs, device=self.dev, dtype=torch.int64)
        owners = []
        offsets = []
        for i, s in enumerate(self.sizes):
            owners.extend([i] * (s // BLOCK))
            offsets.extend(range(0, s, BLOCK))
        self.tiles = len(owners)
        self.owner = torch.tensor(owners, device=self.dev, dtype=torch.int32)
        self.offset = torch.tensor(offsets, device=self.dev, dtype=torch.int32)
        self.betas = torch.tensor(self.beta, device=self.dev, dtype=torch.float32)[
            :, None
        ]
        self.steps = torch.empty(self.n, device=self.dev, dtype=torch.float32)

    def addresses(self):
        states = [self.opt.state[p] for p in self.group["params"]]
        return [*self.group["params"]] + [st[k] for k in STATE_KEYS for st in states]

    def ready(self, grads):
        # Adapter and moment storage live for the run. Gradients are new
        # each iteration. Retain real tensor references through launch.
        if (
            len(grads) != self.n
            or not compatible(self.opt)
            or self.group is not self.opt.param_groups[0]
            or self.beta != self.group["betas"]
            or self.dev.index != torch.cuda.current_device()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        try:
            live = self.addresses()
        except KeyError:
            return False
        if len(live) != len(self.refs) or any(
            a is not b
            or a.data_ptr() != ptr
            or a.numel() != size
            or not a.is_contiguous()
            for a, b, ptr, size in zip(live, self.refs, self.ptrs, self.lengths)
        ):
            return False
        return all(
            g is p.grad
            and g.device == self.dev
            and g.dtype == torch.float32
            and g.numel() == n
            and g.is_contiguous()
            and not g.is_sparse
            for p, g, n in zip(self.ps, grads, self.sizes)
        )

    @torch.no_grad()
    def apply(self, grads, coef):
        group = self.group
        b1, b2 = self.beta
        gptr = torch.tensor(
            [g.data_ptr() for g in grads], device=self.dev, dtype=torch.int64
        )
        _advance[(triton.cdiv(self.n, 128),)](self.table, self.steps, self.n, 128)
        # Use the same CUDA pow implementation as torch fused AdamW. A
        # fast-math approximation here changes small-step bias correction.
        powers = torch.pow(self.betas, self.steps[None, :])
        _adam[(self.tiles,)](
            self.table,
            gptr,
            powers,
            self.owner,
            self.offset,
            coef,
            self.n,
            b1,
            b2,
            group["eps"],
            group["lr"],
            group["weight_decay"],
            BLOCK,
            num_warps=4,
        )
        torch.autograd.graph.increment_version(self.refs)
        torch.autograd.graph.increment_version(grads)


def probe():
    from backward_engine import compare, faster

    gen = torch.Generator(device="cuda").manual_seed(10213)
    # A synthetic slice of the rank-32 adapter. Use a private generator so
    # enabling a benchmark cannot change model initialisation or data order.
    dims = [98304] * 120 + [524288, 262144] * 12
    kw = dict(lr=1.0e-4, weight_decay=0.01, betas=(0.9, 0.95), fused=True)

    def new(size):
        return torch.randn(size, device="cuda", generator=gen, dtype=torch.float32)

    x = [new(size) for size in dims]
    y = [p.clone() for p in x]
    left = torch.optim.AdamW(x, **kw)
    right = torch.optim.AdamW(y, **kw)
    for a, b in zip(x, y):
        a.grad = new(a.numel()) * 0.01
        b.grad = a.grad.clone()
    left.step()
    right.step()
    plan = Plan(right)

    def native():
        torch._foreach_mul_([p.grad for p in x], coef)
        left.step()

    def candidate():
        grads = [p.grad for p in y]
        if not plan.ready(grads):
            raise ValueError("AdamW guard failed")
        plan.apply(grads, coef)

    exact = True
    for i, c in enumerate((1.0, 0.36, 1.0, 1.0)):
        coef = torch.full((), c, device="cuda")
        if i == 2:
            for opt in (left, right):
                opt.param_groups[0]["lr"] = 3.0e-5
        native()
        candidate()
        refs = x + [left.state[p][k] for k in STATE_KEYS for p in x]
        exact = exact and all(torch.equal(a, b) for a, b in zip(refs, plan.refs))
    old, new_ms = compare(native, candidate, 3)
    return dict(
        shape=[len(x), sum(dims)],
        native_ms=old,
        kernel_ms=new_ms,
        exact=exact,
        enabled=exact and faster(old, new_ms),
    )


def connect(bundle, limit, report):
    """Keep the bundle's finite check and schedule on either side of the pair."""
    opt = bundle.optimizer
    if not compatible(opt) or opt.param_groups[0]["betas"] != (0.9, 0.95) or limit <= 0:
        report["reason"] = "优化器或参数组不匹配"
        return
    native = opt.step
    clip = bundle.clip
    plan = None
    pending = None

    def defer(grads, norm):
        nonlocal pending
        pending = (grads, norm)

    def update(*args, **kwargs):
        nonlocal plan, pending
        pair, pending = pending, None
        if pair is None:
            return native(*args, **kwargs)
        grads, norm = pair
        group = opt.param_groups[0]
        # Let torch initialise the state on the first successful update.
        if (
            not args
            and not kwargs
            and group["params"]
            and len(grads) == len(group["params"])
            and "step" in opt.state.get(group["params"][0], {})
        ):
            if plan is None and not report.get("reason"):
                try:
                    plan = Plan(opt)
                except (ValueError, KeyError, RuntimeError) as exc:
                    report["reason"] = type(exc).__name__
            if (
                plan is not None
                and norm.numel() == 1
                and norm.dtype == torch.float32
                and norm.device == plan.dev
                and plan.ready(grads)
            ):
                coef = (limit / (norm + 1.0e-6)).clamp(max=1.0)
                plan.apply(grads, coef)
                opt._opt_called = True
                report["hits"] += 1
                return None
        report["fallback"] += 1
        clip(grads, norm)
        return native(*args, **kwargs)

    update._wrapped_by_lr_sched = getattr(native, "_wrapped_by_lr_sched", False)
    bundle.clip = defer
    opt.step = update
