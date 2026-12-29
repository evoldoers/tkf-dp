"""Regression: the GTR eigendecomposition on a degenerate spectrum.

An all-ones-off-diagonal exchangeability makes the GTR generator's spectrum
maximally degenerate: on an alphabet of size A the eigenvalues are -1 with
multiplicity A-1 and 0 once. The basis of a degenerate eigenspace is not
unique, and jnp.linalg.eig is free to return a COMPLEX one. Under jax 0.12.2
it did, with max |Im| = 0.46, where numpy and jax 0.10.2 returned a real
basis for the identical matrix. gtr_eigendecomp_batch_jax used to discard the
imaginary part and invert what was left, which collapsed four columns to rank
three and then returned NaN, because jnp.linalg.inv yields NaN on a singular
matrix rather than raising as numpy does. The NaN reached a Gibbs sampler's
categorical draw and surfaced as "Probabilities contain NaN" in
test_gibbs_cn_kvmap.

The function now diagonalises the symmetric similarity D^{1/2} Q D^{-1/2}
with eigh, whose basis is orthonormal however degenerate the spectrum, and
builds the inverse as a transpose. These tests pin that: they check the two
defining identities rather than any particular basis, since the basis is
genuinely not unique and must not be asserted.
"""
from __future__ import annotations

import numpy as np
import pytest


def _eig(pi_field, S):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from tkfdp.coupling.dynfield.phylo_elbo.tree_log_lik_jax import (
        gtr_eigendecomp_batch_jax)
    xi, U, Uinv = gtr_eigendecomp_batch_jax(jnp.asarray(pi_field),
                                            jnp.asarray(S))
    return np.asarray(xi), np.asarray(U), np.asarray(Uinv)


def _Q(pi, S):
    off = S * pi[None, :]
    return off - np.diag(off.sum(axis=1))


# (label, A, exchangeability builder) -- the degenerate cases are the point.
CASES = [
    ('uniform-S-A4', 4, lambda A, rng: np.ones((A, A)) - np.eye(A)),
    ('uniform-S-A20', 20, lambda A, rng: np.ones((A, A)) - np.eye(A)),
    ('generic-S-A4', 4, lambda A, rng: _sym(rng.random((A, A)))),
    ('generic-S-A20', 20, lambda A, rng: _sym(rng.random((A, A)))),
]


def _sym(M):
    M = M + M.T
    np.fill_diagonal(M, 0.0)
    return M


@pytest.mark.parametrize('label,A,build_S', CASES, ids=[c[0] for c in CASES])
def test_decomposition_reconstructs_the_generator(label, A, build_S):
    """U diag(xi) Uinv == Q and U Uinv == I, whatever basis eigh picked."""
    rng = np.random.default_rng(7)
    S = build_S(A, rng)
    pi_field = rng.dirichlet(np.ones(A), size=(3, 2))
    xi, U, Uinv = _eig(pi_field, S)

    assert np.isfinite(xi).all(), 'eigenvalues are not all finite'
    assert np.isfinite(U).all(), 'eigenvectors are not all finite'
    assert np.isfinite(Uinv).all(), 'the inverse is not all finite'

    for k in range(pi_field.shape[0]):
        for ell in range(pi_field.shape[1]):
            u, ui, x = U[k, ell], Uinv[k, ell], xi[k, ell]
            assert np.abs(u @ ui - np.eye(A)).max() < 1e-10, (
                f'{label} k={k} l={ell}: U Uinv is not the identity')
            assert np.abs(u @ np.diag(x) @ ui
                          - _Q(pi_field[k, ell], S)).max() < 1e-10, (
                f'{label} k={k} l={ell}: U diag(xi) Uinv does not rebuild Q')


@pytest.mark.parametrize('label,A,build_S', CASES, ids=[c[0] for c in CASES])
def test_the_kernel_is_stochastic_at_every_time(label, A, build_S):
    """exp(Qt) must have unit rows and no negative entry, for t from 0 up."""
    rng = np.random.default_rng(11)
    S = build_S(A, rng)
    pi_field = rng.dirichlet(np.ones(A), size=(2, 2))
    xi, U, Uinv = _eig(pi_field, S)

    for k in range(pi_field.shape[0]):
        for ell in range(pi_field.shape[1]):
            u, ui, x = U[k, ell], Uinv[k, ell], xi[k, ell]
            for t in (0.0, 1e-6, 0.1, 1.0, 10.0, 100.0):
                P = u @ np.diag(np.exp(x * t)) @ ui
                assert np.isfinite(P).all(), f'{label}: kernel not finite at t={t}'
                assert np.abs(P.sum(axis=1) - 1.0).max() < 1e-10, (
                    f'{label}: rows of exp(Qt) do not sum to 1 at t={t}')
                assert P.min() > -1e-10, (
                    f'{label}: exp(Qt) has a negative entry at t={t}')
            # t = 0 is the identity exactly.
            P0 = u @ np.diag(np.exp(x * 0.0)) @ ui
            assert np.abs(P0 - np.eye(A)).max() < 1e-10, (
                f'{label}: exp(Q*0) is not the identity')


def test_the_spectrum_really_is_degenerate():
    """Without this the other tests could pass on a non-degenerate case."""
    A = 4
    rng = np.random.default_rng(7)
    S = np.ones((A, A)) - np.eye(A)
    pi_field = rng.dirichlet(np.ones(A), size=(3, 2))
    xi, _, _ = _eig(pi_field, S)
    for k in range(3):
        for ell in range(2):
            w = np.sort(xi[k, ell])
            # A-1 copies of -1 and a single 0.
            assert np.abs(w[:A - 1] - (-1.0)).max() < 1e-10, (
                f'k={k} l={ell}: expected {A - 1} eigenvalues at -1, got {w}')
            assert abs(w[-1]) < 1e-10, (
                f'k={k} l={ell}: expected a zero eigenvalue, got {w}')


def test_a_tiny_stationary_probability_costs_only_a_few_digits():
    """D^{-1/2} divides by sqrt(pi), so a small pi is the conditioning cost.

    cond(U) grows as sqrt(pi_max / pi_min) and the absolute error floor as
    eps / sqrt(pi_min), so the loss is a few digits out of sixteen rather than
    a failure: about one digit at pi_min = 1e-3 and four at 1e-9. The
    tolerances below are per-case for that reason, and they are what the test
    is asserting. Do not read this as exactness.
    """
    A = 4
    S = np.ones((A, A)) - np.eye(A)
    # (pi_min, tolerance) -- roughly eps / sqrt(pi_min), with margin.
    for eps, tol in ((1e-3, 1e-13), (1e-6, 1e-11), (1e-9, 1e-9)):
        pi = np.array([[[eps, 0.3, 0.3, 1.0 - eps - 0.6]]])
        xi, U, Uinv = _eig(pi, S)
        u, ui, x = U[0, 0], Uinv[0, 0], xi[0, 0]
        assert np.isfinite(U).all() and np.isfinite(Uinv).all(), (
            f'pi_min={eps}: not finite')
        assert np.abs(u @ ui - np.eye(A)).max() < tol, (
            f'pi_min={eps}: U Uinv drifted from the identity by more than {tol}')
        assert np.abs(u @ np.diag(x) @ ui - _Q(pi[0, 0], S)).max() < tol, (
            f'pi_min={eps}: Q was not rebuilt to {tol}')
        P = u @ np.diag(np.exp(x * 1.0)) @ ui
        assert np.abs(P.sum(axis=1) - 1.0).max() < tol, (
            f'pi_min={eps}: rows of exp(Qt) do not sum to 1 to {tol}')


def test_a_zero_stationary_probability_returns_nan_rather_than_nonsense():
    """pi_i = 0 must stay loud.

    The sibling decompositions in hr.py and hr_jax.py floor pi at 1e-300
    before taking its square root. Applying a floor only to D, while Q keeps
    the true zero, makes the two describe different chains: the kernel then
    comes back finite and wrong, with a row of exp(Qt) summing to about 5.6e15
    on a measured example, which nothing downstream can detect. Returning NaN
    is the better failure, so this pins it. If a caller needs to tolerate a
    zero frequency, clamp pi upstream AND renormalise, so that Q and D agree.
    """
    A = 4
    S = np.ones((A, A)) - np.eye(A)
    pi = np.array([[[0.0, 1.0 / 3, 1.0 / 3, 1.0 / 3]]])
    _, U, Uinv = _eig(pi, S)
    assert not np.isfinite(U).all() or not np.isfinite(Uinv).all(), (
        'a zero stationary probability returned a finite decomposition; a '
        'floor on sqrt(pi) that Q does not share yields a finite, wrong '
        'kernel, which is worse than NaN')


def test_a_non_symmetric_exchangeability_gives_the_symmetrised_chain():
    """S is required symmetric; a violation must still leave a real chain.

    Symmetrising Q's similarity instead of S repairs the off-diagonal and
    leaves the diagonal built from the original rows of S, which is a
    generator for no S at all: its rows sum to between -0.05 and 0.11 on this
    input rather than to zero. S is therefore symmetrised before Q is built,
    and the answer for a non-symmetric S is the symmetrised model.
    """
    A = 4
    rng = np.random.default_rng(3)
    S_asym = rng.random((A, A))
    np.fill_diagonal(S_asym, 0.0)
    assert np.abs(S_asym - S_asym.T).max() > 0.1, 'fixture is not asymmetric'
    pi = rng.dirichlet(np.ones(A), size=(1, 1))

    xi, U, Uinv = _eig(pi, S_asym)
    Q_rec = U[0, 0] @ np.diag(xi[0, 0]) @ Uinv[0, 0]

    # Whatever it is, it must be a generator: rows sum to zero.
    assert np.abs(Q_rec.sum(axis=1)).max() < 1e-10, (
        f'rows of the reconstructed generator sum to '
        f'{Q_rec.sum(axis=1).tolist()}, so it is a generator for no S')
    # And specifically the symmetrised one.
    Q_sym_model = _Q(pi[0, 0], 0.5 * (S_asym + S_asym.T))
    assert np.abs(Q_rec - Q_sym_model).max() < 1e-10, (
        'a non-symmetric S did not give the symmetrised chain')


def test_no_inverse_of_a_possibly_singular_matrix():
    """The defect was jnp.linalg.inv of real(eig(Q)); neither may come back.

    jnp.linalg.inv returns NaN on a singular matrix instead of raising, so an
    inverse here is silent when it fails. The symmetric route needs none.
    """
    import inspect
    from tkfdp.coupling.dynfield.phylo_elbo.tree_log_lik_jax import (
        gtr_eigendecomp_batch_jax)
    src = inspect.getsource(gtr_eigendecomp_batch_jax)
    body = '\n'.join(line for line in src.splitlines()
                     if not line.lstrip().startswith('#'))
    assert 'linalg.inv' not in body, (
        'gtr_eigendecomp_batch_jax takes a matrix inverse again; the inverse '
        'of an eigenvector matrix is its transpose under eigh, and '
        'jnp.linalg.inv returns NaN rather than raising when it is singular')
    assert 'linalg.eig(' not in body, (
        'gtr_eigendecomp_batch_jax calls the non-symmetric eig again; it may '
        'return a complex basis for a degenerate eigenspace, which is what '
        'produced NaN under jax 0.12.2'
    )
    assert 'linalg.eigh' in body, (
        'gtr_eigendecomp_batch_jax no longer uses eigh')
