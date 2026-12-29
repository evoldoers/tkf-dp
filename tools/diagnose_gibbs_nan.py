"""Dump the state around the NaN in test_kc_vmap_matches_sequential.

The test fails under jax 0.12.2 and passes under 0.10.2 and 0.4.38, and
jaxlib 0.12.2 has no wheel for every developer machine, so the only way to
see the failing numbers is to print them from CI. This script rebuilds the
test's exact inputs, calls the forward directly, and reports where the first
non-finite value appears.

It never asserts. It prints, and exits 0 unless something was non-finite, so
a CI job running it reports the diagnosis rather than a bare failure.
"""
from __future__ import annotations

import os
import sys

import numpy as np


def banner(s):
    print(f"\n{'=' * 72}\n{s}\n{'=' * 72}", flush=True)


def describe(name, a):
    a = np.asarray(a)
    finite = np.isfinite(a)
    print(f"  {name}: shape={a.shape} dtype={a.dtype} "
          f"finite={finite.sum()}/{a.size} "
          f"min={a[finite].min() if finite.any() else 'n/a'} "
          f"max={a[finite].max() if finite.any() else 'n/a'}", flush=True)
    if not finite.all():
        bad = np.asarray(a)[~finite]
        print(f"    NON-FINITE: {bad[:8].tolist()}", flush=True)
    return bool(finite.all())


def main():
    banner("environment")
    import jax
    import jaxlib
    import scipy
    print(f"  python   {sys.version.split()[0]}")
    print(f"  jax      {jax.__version__}")
    print(f"  jaxlib   {jaxlib.__version__}")
    print(f"  numpy    {np.__version__}")
    print(f"  scipy    {scipy.__version__}")
    print(f"  x64      {jax.config.jax_enable_x64}")
    print(f"  JAX_ENABLE_X64 env = {os.environ.get('JAX_ENABLE_X64')!r}")
    print(f"  backend  {jax.default_backend()}")
    print(f"  devices  {jax.devices()}", flush=True)

    from tkfdp.coupling.dynfield.phylo_elbo.gibbs_cn import gibbs_cn_sweep
    from tkfdp.coupling.dynfield.phylo_elbo.tree import make_cherry
    from tkfdp.coupling.dynfield.phylo_elbo.tree_padded import build_padded_tree
    from tkfdp.coupling.dynfield.phylo_elbo import tree_batch

    # ---- the test's exact inputs -------------------------------------
    banner("inputs (seed 7)")
    rng_a = np.random.default_rng(7)
    L, K_c, A = 2, 3, 4
    pi_field = rng_a.dirichlet(np.ones(A), size=(K_c, L))
    rho = np.full(L, 1.0 / L)
    S = np.ones((A, A)) - np.eye(A)
    rho_chain = 0.05
    ok = describe("pi_field", pi_field)
    print(f"  smallest pi entry: {pi_field.min():.6e}")
    print(f"  pi_field =\n{np.array2string(pi_field, precision=6)}", flush=True)

    n_clusters, m = 6, 3
    clusters_raw = []
    for _ in range(n_clusters):
        leaf_obs = rng_a.integers(0, A, size=(2, m)).astype(np.int32)
        classes = rng_a.integers(0, K_c, size=m).astype(np.int32)
        clusters_raw.append((make_cherry(tau=0.1, leaf_obs=leaf_obs), classes))

    # ---- the generator and its spectrum ------------------------------
    banner("generator spectrum per (class, position)")
    # S has a zero diagonal and is all-ones off it, so the symmetrised
    # generator's spectrum is degenerate whenever pi is near uniform. A
    # repeated eigenvalue makes the eigendecomposition non-unique, which is
    # where a LAPACK kernel swap can change the answer.
    for k in range(K_c):
        for ell in range(L):
            pi = pi_field[k, ell]
            Q = S * pi[None, :]
            Q = Q - np.diag(Q.sum(axis=1))
            sym = np.diag(np.sqrt(pi)) @ Q @ np.diag(1.0 / np.sqrt(pi))
            w = np.linalg.eigvalsh((sym + sym.T) / 2)
            gaps = np.diff(np.sort(w))
            print(f"  k={k} l={ell}: pi_min={pi.min():.4e} "
                  f"eig={np.sort(w).round(6).tolist()} "
                  f"min_gap={gaps.min():.3e}", flush=True)
            ok &= describe(f"    Q[k={k},l={ell}]", Q)

    # ---- the eigendecomposition the forward is built on ---------------
    # This is the prime suspect: gtr_eigendecomp_batch_jax calls
    # jnp.linalg.eig on a NON-symmetric Q, discards the imaginary part of
    # both the eigenvalues and the eigenvectors, and then inverts the real
    # part with jnp.linalg.inv. jnp.linalg.inv returns all-NaN on a singular
    # matrix where numpy raises, so a rank-deficient real(U) becomes a silent
    # NaN. S = ones - eye makes the spectrum exactly 3-fold degenerate, so
    # the eigenvectors for that eigenvalue are not unique and nothing makes
    # LAPACK return an independent triple.
    banner("gtr_eigendecomp_batch_jax, per class and position")
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from tkfdp.coupling.dynfield.phylo_elbo.tree_log_lik_jax import (
        gtr_eigendecomp_batch_jax)
    xi, U, Uinv = gtr_eigendecomp_batch_jax(jnp.asarray(pi_field),
                                            jnp.asarray(S))
    xi = np.asarray(xi); U = np.asarray(U); Uinv = np.asarray(Uinv)
    print(f"  dtypes: xi={xi.dtype} U={U.dtype} Uinv={Uinv.dtype}", flush=True)
    for k in range(K_c):
        for ell in range(L):
            u, ui, x = U[k, ell], Uinv[k, ell], xi[k, ell]
            fu, fi = np.isfinite(u).all(), np.isfinite(ui).all()
            cond = np.linalg.cond(u) if fu else float('nan')
            rank = np.linalg.matrix_rank(u) if fu else -1
            recon = (float(np.abs(u @ np.diag(x) @ ui
                                  - (S * pi_field[k, ell][None, :]
                                     - np.diag((S * pi_field[k, ell][None, :]).sum(1)))).max())
                     if fu and fi else float('nan'))
            print(f"  k={k} l={ell}: pi_min={pi_field[k, ell].min():.4e}  "
                  f"xi_finite={np.isfinite(x).all()}  U_finite={fu}  "
                  f"Uinv_finite={fi}  rank(U)={rank}  cond(U)={cond:.4e}  "
                  f"|U diag(xi) Uinv - Q|={recon:.3e}", flush=True)
            if not (fu and fi):
                ok = False
                print(f"    xi   = {x.tolist()}")
                print(f"    U    =\n{np.array2string(u, precision=6)}")
                print(f"    Uinv =\n{np.array2string(ui, precision=6)}",
                      flush=True)

    # Separately: what does the raw eig give, before real() and inv()?
    banner("raw jnp.linalg.eig, before real() and inv()")
    Q_off = S[None, None, :, :] * pi_field[:, :, None, :]
    Qb = Q_off - np.eye(A)[None, None, :, :] * Q_off.sum(axis=-1)[..., None]
    w_j, V_j = jnp.linalg.eig(jnp.asarray(Qb))
    w_j = np.asarray(w_j); V_j = np.asarray(V_j)
    print(f"  eigval dtype={w_j.dtype}  eigvec dtype={V_j.dtype}")
    print(f"  max |Im(eigval)| = {np.abs(w_j.imag).max():.4e}")
    print(f"  max |Im(eigvec)| = {np.abs(V_j.imag).max():.4e}", flush=True)
    for k in range(K_c):
        for ell in range(L):
            v = V_j[k, ell]
            print(f"  k={k} l={ell}: |Im(V)|max={np.abs(v.imag).max():.4e}  "
                  f"rank(real(V))={np.linalg.matrix_rank(v.real)}  "
                  f"cond(real(V))={np.linalg.cond(v.real):.4e}  "
                  f"eigvals={np.sort(w_j[k, ell].real).round(8).tolist()}",
                  flush=True)
            # numpy's own eig on the same matrix, for comparison
            wn, vn = np.linalg.eig(Qb[k, ell])
            print(f"           numpy eig: |Im(V)|max={np.abs(vn.imag).max():.4e}  "
                  f"rank(real(V))={np.linalg.matrix_rank(vn.real)}  "
                  f"cond(real(V))={np.linalg.cond(vn.real):.4e}", flush=True)

    # ---- call the forward directly -----------------------------------
    banner("forward, called directly per cluster and class")
    fwd_pad = tree_batch.bucketed_tree_log_lik_padded
    first_bad = None
    for ci, (tree, classes) in enumerate(clusters_raw):
        pt = build_padded_tree(tree)
        for n in range(m):
            variants = np.tile(classes[None, :], (K_c, 1))
            for c in range(K_c):
                variants[c, n] = c
            batch = [(pt, variants[c]) for c in range(K_c)]
            ll = fwd_pad(batch, rho, pi_field, S, rho_chain)
            arr = np.asarray(ll)
            print(f"  cluster={ci} site={n}: dtype={arr.dtype} "
                  f"ll={arr.tolist()}", flush=True)
            if not np.isfinite(arr).all():
                ok = False
                if first_bad is None:
                    first_bad = (ci, n, arr.copy(), variants.copy())

    if first_bad is not None:
        ci, n, arr, variants = first_bad
        banner("FIRST NON-FINITE FORWARD")
        print(f"  cluster={ci} site={n}")
        print(f"  ll = {arr.tolist()}")
        print(f"  class variants = {variants.tolist()}")
        tree, classes = clusters_raw[ci]
        print(f"  classes   = {classes.tolist()}")
        print(f"  leaf_obs  = {np.asarray(tree.leaf_obs).tolist()}", flush=True)

    # ---- and the sequential path -------------------------------------
    banner("sequential path, same inputs")
    for ci, (tree, classes) in enumerate(clusters_raw[:2]):
        for c in range(K_c):
            trial = classes.copy()
            trial[0] = c
            ll = fwd_pad([(build_padded_tree(tree), trial)], rho, pi_field,
                         S, rho_chain)
            arr = np.asarray(ll)
            print(f"  cluster={ci} c={c}: {arr.tolist()}", flush=True)
            ok &= np.isfinite(arr).all()

    # ---- finally, the sweep itself -----------------------------------
    banner("the sweep (what the test runs)")
    for padded in (False, True):
        cl = [((build_padded_tree(t) if padded else t), c.copy())
              for t, c in clusters_raw]
        try:
            out, info = gibbs_cn_sweep(cl, pi_field, rho, S, rho_chain, K_c,
                                       np.random.default_rng(99),
                                       padded=padded)
            print(f"  padded={padded}: OK  info={info}", flush=True)
        except Exception as exc:                       # noqa: BLE001
            ok = False
            print(f"  padded={padded}: {type(exc).__name__}: {exc}",
                  flush=True)

    banner("verdict")
    print(f"  everything finite: {ok}", flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
