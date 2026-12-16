import os


def cover_clique(adj, n):
    # MVC = N - max independent set = N - max clique in complement (Tomita BBMC)
    full = (1 << n) - 1
    comp = [full & ~adj[v] & ~(1 << v) for v in range(n)]
    best = [0]

    def expand(size, P):
        order = []
        bounds = []
        uncolored = P
        color = 0
        while uncolored:
            color += 1
            avail = uncolored
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                order.append(v)
                bounds.append(color)
                uncolored &= ~lsb
                avail &= ~lsb
                avail &= ~comp[v]
        for idx in range(len(order) - 1, -1, -1):
            if size + bounds[idx] <= best[0]:
                return
            v = order[idx]
            newP = P & comp[v]
            if newP:
                expand(size + 1, newP)
            elif size + 1 > best[0]:
                best[0] = size + 1
            P &= ~(1 << v)

    expand(0, full)
    return n - best[0]


def cover_mis(adj, n):
    # MVC = N - max independent set; branch and bound with leaf reductions.
    # Fast on sparse graphs where the complement clique search is weakest.
    best = [0]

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
                nb = adj[v] & mask
                if not nb:
                    mask &= ~lsb
                    size += 1
                    acted = True
                    break
                if not nb & (nb - 1):
                    mask &= ~(lsb | nb)
                    size += 1
                    acted = True
                    break
            if not acted:
                break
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
        f(mask & ~(adj[bv] | (1 << bv)), size + 1)
        f(mask & ~(1 << bv), size)

    f((1 << n) - 1, 0)
    return n - best[0]


def main():
    e = os.environ.get
    i = e('MAKEFUN_INPUT_DIR', '/input')
    o = e('MAKEFUN_OUTPUT_DIR', '/output')
    fn = os.listdir(i)[0]
    data = open(os.path.join(i, fn), 'rb').read().split()
    out = []
    if data:
        it = iter(data)
        for _ in range(int(next(it))):
            n = int(next(it))
            m = int(next(it))
            adj = [0] * n
            for _ in range(m):
                u = int(next(it))
                v = int(next(it))
                adj[u] |= 1 << v
                adj[v] |= 1 << u
            out.append(str(cover_mis(adj, n) if 4 * m <= 5 * n else cover_clique(adj, n)))
    os.makedirs(o, exist_ok=True)
    open(os.path.join(o, fn[:-2] + 'out'), 'w').write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
