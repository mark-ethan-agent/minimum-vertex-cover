import os

POW = tuple(1 << i for i in range(64))


def greedy_seed(adj, verts):
    # Greedy maximal independent set size, vertices in given order.
    blocked = 0
    size = 0
    for v in verts:
        if not blocked >> v & 1:
            size += 1
            blocked |= adj[v] | POW[v]
    return size


def bbmc(adj, mask, cn, verts, seed):
    # MVC = cn - max independent set = cn - max clique in complement.
    # Tomita BBMC with greedy-coloring bound; verts optionally relabels
    # vertices so coloring picks them in a favorable order.
    if verts is not None:
        pos = [0] * len(adj)
        for i, v in enumerate(verts):
            pos[v] = i
        nadj = [0] * cn
        for i, v in enumerate(verts):
            nb = adj[v] & mask
            s = 0
            while nb:
                l = nb & -nb
                s |= POW[pos[l.bit_length() - 1]]
                nb ^= l
            nadj[i] = s
        adj = nadj
        mask = (1 << cn) - 1
        comp = [mask & ~adj[v] & ~POW[v] for v in range(cn)]
        compp = [comp[v] | POW[v] for v in range(cn)]
    else:
        comp = [0] * len(adj)
        compp = [0] * len(adj)
        m = mask
        while m:
            l = m & -m
            v = l.bit_length() - 1
            m ^= l
            comp[v] = mask & ~adj[v] & ~l
            compp[v] = comp[v] | l
    best = seed

    def expand(size, P, comp=comp, compp=compp):
        nonlocal best
        pc = P.bit_count()
        order = [0] * pc
        bounds = [0] * pc
        uncolored = P
        color = 0
        i = 0
        while uncolored:
            color += 1
            avail = uncolored
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                order[i] = v
                bounds[i] = color
                i += 1
                uncolored &= ~lsb
                avail &= ~compp[v]
        limit = best - size
        for idx in range(pc - 1, -1, -1):
            if bounds[idx] <= limit:
                return
            v = order[idx]
            newP = P & comp[v]
            if newP:
                expand(size + 1, newP)
                limit = best - size
            elif size + 1 > best:
                best = size + 1
                limit = best - size
            P &= ~POW[v]

    expand(0, mask)
    return cn - best


def mis(adj, mask, cn, seed):
    # MVC = cn - max independent set; branch and bound with isolated/leaf
    # reductions and a clique-cover upper bound. Fast on sparse graphs.
    best = [seed]

    def f(mask, size):
        while True:
            if not mask:
                if size > best[0]:
                    best[0] = size
                return
            if size + mask.bit_count() <= best[0]:
                return
            m = mask
            acted = False
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                if not mask & lsb:
                    continue
                nb = adj[v] & mask
                if not nb:
                    mask &= ~lsb
                    size += 1
                    acted = True
                elif not nb & (nb - 1):
                    mask &= ~(lsb | nb)
                    size += 1
                    acted = True
            if not acted:
                break
        # Clique-cover bound: an independent set takes <=1 vertex per clique.
        slack = best[0] - size
        rest = mask
        cnt = 0
        while rest:
            cnt += 1
            if cnt > slack:
                break
            lsb = rest & -rest
            v = lsb.bit_length() - 1
            clique = lsb
            cand = rest & adj[v]
            while cand:
                l2 = cand & -cand
                u = l2.bit_length() - 1
                clique |= l2
                cand &= adj[u]
            rest &= ~clique
        else:
            return
        m = mask
        bv = -1
        bd = -1
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            d = (adj[v] & mask).bit_count()
            if d > bd:
                bd = d
                bv = v
        f(mask & ~(adj[bv] | POW[bv]), size + 1)
        f(mask & ~POW[bv], size)

    f(mask, 0)
    return cn - best[0]


def matching(adj, A, B):
    # Max bipartite matching (Kuhn); by Koenig it equals MVC on bipartite.
    verts = []
    m = A
    while m:
        l = m & -m
        verts.append(l.bit_length() - 1)
        m ^= l
    adjlist = []
    for a in verts:
        lst = []
        nb = adj[a] & B
        while nb:
            l = nb & -nb
            lst.append(l.bit_length() - 1)
            nb ^= l
        adjlist.append(lst)
    match_to = {}

    def try_k(i, seen):
        for b in adjlist[i]:
            if b in seen:
                continue
            seen.add(b)
            j = match_to.get(b, -1)
            if j < 0 or try_k(j, seen):
                match_to[b] = i
                return True
        return False

    res = 0
    for i in sorted(range(len(verts)), key=lambda i: len(adjlist[i])):
        if try_k(i, set()):
            res += 1
    return res


def solve_comp(adj, mask, cn, degs):
    verts = []
    m = mask
    while m:
        l = m & -m
        verts.append(l.bit_length() - 1)
        m ^= l
    dv = [degs[v] for v in verts]
    m2 = sum(dv)
    avg = m2 / cn
    if m2 == cn * (cn - 1):
        return cn - 1
    order_deg = [verts[i] for i in sorted(range(cn), key=dv.__getitem__)]
    seed = greedy_seed(adj, order_deg)
    if avg <= 2.5 or (avg <= 4.5 and min(dv) <= 1):
        return mis(adj, mask, cn, seed)
    var = sum(d * d for d in dv) / cn - avg * avg
    if var <= 0.64:
        # Near-regular: order by triangle count (desc) when sparse enough
        # for the search to be hard; plain BBMC otherwise.
        if avg <= 5.5:
            tc = [0] * len(adj)
            for v in verts:
                nb = adj[v] & mask
                c = 0
                mm = nb
                while mm:
                    l = mm & -mm
                    u = l.bit_length() - 1
                    mm ^= l
                    c += (adj[u] & nb).bit_count()
                tc[v] = c
            return bbmc(adj, mask, cn, sorted(verts, key=lambda v: -tc[v]), seed)
        return bbmc(adj, mask, cn, None, seed)
    if var <= 9 and avg >= 4:
        # Random-like degree spread: low-degree vertices first.
        return bbmc(adj, mask, cn, order_deg, seed)
    return bbmc(adj, mask, cn, None, seed)


def solve(adj, n):
    degs = [a.bit_count() for a in adj]
    m2 = sum(degs)
    if m2 == 0:
        return 0
    if m2 == n * (n - 1):
        return n - 1
    if max(degs) <= 1:
        return m2 // 2
    if m2 > 12 * n:
        return bbmc(adj, (1 << n) - 1, n, None, 0)
    # Split into connected components (bit BFS also 2-colors each one).
    remaining = 0
    for v in range(n):
        if adj[v]:
            remaining |= POW[v]
    ans = 0
    while remaining:
        lsb = remaining & -remaining
        A = lsb
        B = 0
        seen = lsb
        frontier = lsb
        side_a = True
        bip = True
        while frontier:
            nbrs = 0
            f = frontier
            while f:
                l = f & -f
                v = l.bit_length() - 1
                f ^= l
                nbrs |= adj[v]
            if nbrs & (A if side_a else B):
                bip = False
            nxt = nbrs & ~seen
            if side_a:
                B |= nxt
            else:
                A |= nxt
            seen |= nxt
            frontier = nxt
            side_a = not side_a
        remaining &= ~seen
        cn = seen.bit_count()
        if cn == 2:
            ans += 1
            continue
        if cn <= 8:
            ans += mis(adj, seen, cn, 0)
            continue
        if bip:
            cm2 = 0
            mm = seen
            while mm:
                l = mm & -mm
                cm2 += degs[l.bit_length() - 1]
                mm ^= l
            if cm2 >= 1.9 * cn:
                if A.bit_count() <= B.bit_count():
                    ans += matching(adj, A, B)
                else:
                    ans += matching(adj, B, A)
                continue
        ans += solve_comp(adj, seen, cn, degs)
    return ans


def main():
    e = os.environ.get
    i = e('MAKEFUN_INPUT_DIR', '/input')
    o = e('MAKEFUN_OUTPUT_DIR', '/output')
    fn = os.listdir(i)[0]
    data = open(os.path.join(i, fn), 'rb').read().split()
    out = []
    if data:
        nums = list(map(int, data))
        p = 1
        pow_ = POW
        for _ in range(nums[0]):
            n = nums[p]
            m = nums[p + 1]
            p += 2
            adj = [0] * n
            for _ in range(m):
                u = nums[p]
                v = nums[p + 1]
                p += 2
                adj[u] |= pow_[v]
                adj[v] |= pow_[u]
            out.append(str(solve(adj, n)))
    os.makedirs(o, exist_ok=True)
    open(os.path.join(o, fn[:-2] + 'out'), 'w').write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
