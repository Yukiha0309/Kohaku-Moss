"""Deterministic, budget-constrained batches on the planner's post-fit items.

Use exact cached text lengths. Never edit a PlanItem or its augmentation,
repeat count, loss mask or pre-existing overlong policy. Plan inside each
upstream resolution stream. Keep the original order if no score improves.
"""


def sequential(sizes, budget, cap):
    batches = []
    total = 0
    for i, n in enumerate(sizes):
        if not batches or len(batches[-1]) == cap or total + n > budget:
            batches.append([])
            total = 0
        batches[-1].append(i)
        total += n
    return batches


def fit(sizes, budget, cap, window):
    """Best fit, then place into the least loaded of that many bins if possible."""
    result = []
    for start in range(0, len(sizes), window):
        ids = range(start, min(start + window, len(sizes)))
        order = sorted(ids, key=lambda i: -sizes[i])
        bins = []
        loads = []
        for i in order:
            j = max(
                (
                    j
                    for j, w in enumerate(loads)
                    if w + sizes[i] <= budget and len(bins[j]) < cap
                ),
                key=loads.__getitem__,
                default=-1,
            )
            if j < 0:
                j = len(bins)
                bins.append([])
                loads.append(0)
            bins[j].append(i)
            loads[j] += sizes[i]
        # Rebalance uneven bins without increasing the number of updates.
        balanced = [[] for _ in bins]
        totals = [0] * len(bins)
        for i in order:
            j = min(
                (
                    j
                    for j, w in enumerate(totals)
                    if w + sizes[i] <= budget and len(balanced[j]) < cap
                ),
                key=totals.__getitem__,
                default=-1,
            )
            if j < 0:
                break
            balanced[j].append(i)
            totals[j] += sizes[i]
        else:
            if sum(w * w for w in totals) < sum(w * w for w in loads):
                bins = balanced
        # Avoid a size curriculum: use the epoch's shuffled occurrence order.
        result.extend(sorted((sorted(b) for b in bins), key=lambda b: b[0]))
    return result


def score(batches, sizes):
    loads = [sum(sizes[i] for i in batch) for batch in batches]
    return len(batches), sum(w * w for w in loads)


def choose(sizes, budget, cap, window):
    if budget < 1 or cap < 1 or window < 1 or any(n <= 0 or n > budget for n in sizes):
        raise ValueError("输入超出 Token 预算，请检查缓存和超长处理。")
    baseline = sequential(sizes, budget, cap)
    if not sizes or cap == 1 or min(sizes) * 2 > budget:
        return baseline, len(baseline)
    candidate = fit(sizes, budget, cap, window)
    if score(candidate, sizes) < score(baseline, sizes):
        return candidate, len(baseline)
    return baseline, len(baseline)


class Packing:
    def __init__(self, window, report):
        self.window = window
        self.report = report
        report.update(
            window=window,
            plans=0,
            samples=0,
            before=0,
            after=0,
            tokens=0,
            budget=0,
            largest=0,
            changed=0,
        )

    def __call__(self, items, tokens, limits):
        if len(items) != len(tokens):
            raise ValueError("样本数与 Token 记录数量不匹配。")
        sizes = list(map(int, tokens))
        budget = limits.max_tokens
        batches, count = choose(sizes, budget, limits.cap(len(items)), self.window)
        r = self.report
        r["plans"] += 1
        r["before"] += count
        r["after"] += len(batches)
        r["samples"] += len(items)
        r["tokens"] += sum(sizes)
        r["budget"] = budget
        r["changed"] += int(
            any(i != v for i, v in enumerate(j for b in batches for j in b))
        )
        r["largest"] = max(
            r["largest"], max((sum(sizes[i] for i in b) for b in batches), default=0)
        )
        return [[items[i] for i in b] for b in batches]

    def install(self):
        from kohakumoss_data.resolution.batching import BATCHINGS

        BATCHINGS["tokens"] = self
