//! Learnable cellular-sheaf Laplacians with an identity-sheaf ablation
//! built in — the honest baseline the literature keeps rediscovering
//! (sheaf Laplacian learning, arXiv:2501.19207 line; necessity-of-learnable
//! -maps ablations 2026).
//!
//! A cellular sheaf assigns a stalk `R^d` to each vertex and a restriction
//! map `F_{v<e}: R^d -> R^d` to each vertex-edge incidence. The coboundary
//! `(delta x)_e = F_{u<e} x_u - F_{v<e} x_v` gives the sheaf Laplacian
//! `L = delta^T delta` (PSD by construction) and Dirichlet energy
//! `x^T L x = ||delta x||^2`: disagreement that the sheaf cannot reconcile.
//! Identity maps recover the ordinary graph Laplacian (oversmoothing on
//! heterophilous data); learned maps can encode sign flips / rotations so
//! disagreeing neighbours become consistent sections.
//!
//! This crate: exact coboundary/Laplacian/energy, gradient learning of
//! restriction maps from signals assumed near-consistent (minimise energy
//! plus a pull toward identity), diffusion `x <- x - eta L x`, and an
//! ablation report that says plainly when learned maps do **not** beat
//! identity. No neural network, no autodiff — analytic gradients, zero deps.
#![allow(clippy::needless_range_loop)] // index loops mirror the maths

/// Dense matrix, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}
impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Mat {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }
    pub fn identity(d: usize) -> Self {
        let mut m = Mat::zeros(d, d);
        for i in 0..d {
            m.data[i * d + i] = 1.0;
        }
        m
    }
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        (0..self.rows)
            .map(|i| (0..self.cols).map(|j| self.get(i, j) * x[j]).sum())
            .collect()
    }
    pub fn transpose_mul_vec(&self, y: &[f64]) -> Vec<f64> {
        (0..self.cols)
            .map(|j| (0..self.rows).map(|i| self.get(i, j) * y[i]).sum())
            .collect()
    }
    pub fn frobenius_sq(&self) -> f64 {
        self.data.iter().map(|v| v * v).sum()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    BadEdge(usize, usize),
    BadDim,
    EmptySignals,
    NonFinite,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

/// Cellular sheaf: `n` vertices, stalk dimension `d`, one restriction map
/// per edge end (`maps[2e]` for `edges[e].0`, `maps[2e+1]` for `edges[e].1`).
#[derive(Clone, Debug)]
pub struct Sheaf {
    pub n: usize,
    pub d: usize,
    pub edges: Vec<(usize, usize)>,
    pub maps: Vec<Mat>,
}
impl Sheaf {
    pub fn identity(n: usize, d: usize, edges: Vec<(usize, usize)>) -> Result<Self, Error> {
        Self::check(n, &edges)?;
        let maps = (0..2 * edges.len()).map(|_| Mat::identity(d)).collect();
        Ok(Sheaf { n, d, edges, maps })
    }
    pub fn with_maps(
        n: usize,
        d: usize,
        edges: Vec<(usize, usize)>,
        maps: Vec<Mat>,
    ) -> Result<Self, Error> {
        Self::check(n, &edges)?;
        if maps.len() != 2 * edges.len() || maps.iter().any(|m| m.rows != d || m.cols != d) {
            return Err(Error::BadDim);
        }
        Ok(Sheaf { n, d, edges, maps })
    }
    fn check(n: usize, edges: &[(usize, usize)]) -> Result<(), Error> {
        for &(a, b) in edges {
            if a >= n || b >= n || a == b {
                return Err(Error::BadEdge(a, b));
            }
        }
        Ok(())
    }
    /// Coboundary applied to a 0-cochain `x` (length `n*d`) -> `edges.len()*d`.
    pub fn coboundary(&self, x: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.edges.len() * self.d);
        for (e, &(u, v)) in self.edges.iter().enumerate() {
            let a = self.maps[2 * e].mul_vec(&x[u * self.d..(u + 1) * self.d]);
            let b = self.maps[2 * e + 1].mul_vec(&x[v * self.d..(v + 1) * self.d]);
            out.extend(a.iter().zip(&b).map(|(p, q)| p - q));
        }
        out
    }
    /// Dirichlet energy `||delta x||^2 = x^T L x >= 0`.
    pub fn energy(&self, x: &[f64]) -> f64 {
        self.coboundary(x).iter().map(|v| v * v).sum()
    }
    /// Full sheaf Laplacian `L = delta^T delta`, `(n*d) x (n*d)`, symmetric PSD.
    pub fn laplacian(&self) -> Mat {
        let nd = self.n * self.d;
        let mut l = Mat::zeros(nd, nd);
        for (e, &(u, v)) in self.edges.iter().enumerate() {
            for (sign_i, (vi, mi)) in [(1.0, (u, 2 * e)), (-1.0, (v, 2 * e + 1))] {
                for (sign_j, (vj, mj)) in [(1.0, (u, 2 * e)), (-1.0, (v, 2 * e + 1))] {
                    let (a, b) = (&self.maps[mi], &self.maps[mj]);
                    for i in 0..self.d {
                        for j in 0..self.d {
                            let s: f64 = (0..self.d).map(|k| a.get(k, i) * b.get(k, j)).sum();
                            l.data[(vi * self.d + i) * nd + vj * self.d + j] += sign_i * sign_j * s;
                        }
                    }
                }
            }
        }
        l
    }
    /// One sheaf-diffusion step `x - eta * L x` via the coboundary
    /// (never forms `L`): gradient of `energy/2`... note `grad energy = 2 L x`,
    /// so this is gradient descent on `energy/2` with step `eta`.
    pub fn diffuse(&self, x: &[f64], eta: f64) -> Vec<f64> {
        let dx = self.coboundary(x);
        let mut grad = vec![0.0; self.n * self.d]; // delta^T (delta x) = L x
        for (e, &(u, v)) in self.edges.iter().enumerate() {
            let seg = &dx[e * self.d..(e + 1) * self.d];
            let gu = self.maps[2 * e].transpose_mul_vec(seg);
            let gv = self.maps[2 * e + 1].transpose_mul_vec(seg);
            for i in 0..self.d {
                grad[u * self.d + i] += gu[i];
                grad[v * self.d + i] -= gv[i];
            }
        }
        x.iter().zip(&grad).map(|(xi, gi)| xi - eta * gi).collect()
    }
}

#[derive(Clone, Debug)]
pub struct LearnReport {
    pub energy_identity: f64,
    pub energy_learned: f64,
    /// True only if learned maps beat identity by >1% on held-out signals.
    pub learned_beats_identity: bool,
    pub iterations: usize,
}

/// Learn restriction maps from `train` signals (each length `n*d`) by
/// gradient descent on `mean energy + reg * sum ||F - I||_F^2`, starting at
/// identity. The regulariser is the honesty knob: with `reg -> inf` you get
/// the identity sheaf back. Report compares on `test` signals.
#[allow(clippy::too_many_arguments)]
pub fn learn(
    n: usize,
    d: usize,
    edges: Vec<(usize, usize)>,
    train: &[Vec<f64>],
    test: &[Vec<f64>],
    reg: f64,
    lr: f64,
    iterations: usize,
) -> Result<(Sheaf, LearnReport), Error> {
    if train.is_empty() || test.is_empty() {
        return Err(Error::EmptySignals);
    }
    if train
        .iter()
        .chain(test)
        .any(|x| x.len() != n * d || x.iter().any(|v| !v.is_finite()))
    {
        return Err(Error::BadDim);
    }
    let mut sheaf = Sheaf::identity(n, d, edges)?;
    let mean_energy = |s: &Sheaf, sigs: &[Vec<f64>]| {
        sigs.iter().map(|x| s.energy(x)).sum::<f64>() / sigs.len() as f64
    };
    let energy_identity = mean_energy(&sheaf, test);
    for _ in 0..iterations {
        // Gradient wrt map F_{u<e}: (2/T) sum_t r_e x_u^T, r_e = coboundary seg;
        // wrt F_{v<e}: -(2/T) sum_t r_e x_v^T. Plus 2*reg*(F-I).
        let mut grads: Vec<Mat> = sheaf.maps.iter().map(|_| Mat::zeros(d, d)).collect();
        for x in train {
            let dx = sheaf.coboundary(x);
            for (e, &(u, v)) in sheaf.edges.iter().enumerate() {
                let r = &dx[e * d..(e + 1) * d];
                for (idx, (vertex, sign)) in [(2 * e, (u, 1.0)), (2 * e + 1, (v, -1.0))] {
                    for i in 0..d {
                        for j in 0..d {
                            grads[idx].data[i * d + j] +=
                                sign * 2.0 * r[i] * x[vertex * d + j] / train.len() as f64;
                        }
                    }
                }
            }
        }
        for (m, g) in sheaf.maps.iter_mut().zip(&grads) {
            for i in 0..d {
                for j in 0..d {
                    let pull = 2.0 * reg * (m.get(i, j) - if i == j { 1.0 } else { 0.0 });
                    m.data[i * d + j] -= lr * (g.get(i, j) + pull);
                }
            }
        }
        if sheaf
            .maps
            .iter()
            .any(|m| m.data.iter().any(|v| !v.is_finite()))
        {
            return Err(Error::NonFinite);
        }
    }
    let energy_learned = mean_energy(&sheaf, test);
    Ok((
        sheaf,
        LearnReport {
            energy_identity,
            energy_learned,
            learned_beats_identity: energy_learned < 0.99 * energy_identity,
            iterations,
        },
    ))
}

/// Deterministic proving-ground checksum (heterophilic sign-flip recovery).
pub fn proving_checksum() -> u64 {
    let (sheaf, report) = heterophilic_fixture();
    let _ = sheaf;
    ((report.energy_identity * 1e6) as u64) ^ ((report.energy_learned * 1e6) as u64).rotate_left(17)
}

/// Two communities with opposite signs joined by edges: identity sheaf sees
/// huge disagreement; learned maps flip one side and reconcile.
pub fn heterophilic_fixture() -> (Sheaf, LearnReport) {
    // path 0-1-2-3, d=1, true section x = [1,1,-1,-1]-scaled signals
    let edges = vec![(0, 1), (1, 2), (2, 3)];
    let mk = |s: f64| vec![s, s, -s, -s];
    let train: Vec<Vec<f64>> = [0.8, 1.0, 1.2, -0.9].iter().map(|&s| mk(s)).collect();
    let test: Vec<Vec<f64>> = [1.1, -1.3].iter().map(|&s| mk(s)).collect();
    learn(4, 1, edges, &train, &test, 0.01, 0.05, 400).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_sheaf_is_graph_laplacian() {
        let s = Sheaf::identity(3, 1, vec![(0, 1), (1, 2)]).unwrap();
        let l = s.laplacian();
        let expect = [1.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 1.0];
        for (a, b) in l.data.iter().zip(expect) {
            assert!((a - b).abs() < 1e-12);
        }
        // constant section is in the kernel (H^0)
        assert!(s.energy(&[2.0, 2.0, 2.0]) < 1e-12);
    }

    #[test]
    fn laplacian_psd_and_energy_matches_quadratic_form() {
        let mut maps = vec![Mat::identity(2); 4];
        maps[1].data = vec![0.0, -1.0, 1.0, 0.0]; // rotation restriction
        maps[3].data = vec![2.0, 0.0, 0.0, 0.5];
        let s = Sheaf::with_maps(3, 2, vec![(0, 1), (1, 2)], maps).unwrap();
        let x = vec![1.0, -2.0, 0.5, 3.0, -1.0, 0.25];
        let l = s.laplacian();
        let lx = l.mul_vec(&x);
        let quad: f64 = x.iter().zip(&lx).map(|(a, b)| a * b).sum();
        assert!((quad - s.energy(&x)).abs() < 1e-9);
        assert!(quad >= 0.0);
        for i in 0..6 {
            for j in 0..6 {
                assert!((l.get(i, j) - l.get(j, i)).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn learned_maps_reconcile_heterophily_identity_cannot() {
        let (_s, report) = heterophilic_fixture();
        assert!(report.learned_beats_identity, "{report:?}");
        assert!(
            report.energy_learned < 0.05 * report.energy_identity,
            "{report:?}"
        );
    }

    #[test]
    fn homophilic_data_learned_does_not_beat_identity_materially() {
        // Honest ablation: when identity is already right, learning must not
        // claim a win (regulariser keeps it near identity).
        let edges = vec![(0, 1), (1, 2), (2, 3)];
        let mk = |s: f64| vec![s, s, s, s];
        let train: Vec<Vec<f64>> = [0.8, 1.0, 1.2].iter().map(|&s| mk(s)).collect();
        let test: Vec<Vec<f64>> = [1.1].iter().map(|&s| mk(s)).collect();
        let (_s, report) = learn(4, 1, edges, &train, &test, 0.1, 0.05, 200).unwrap();
        assert!(report.energy_identity < 1e-12);
        assert!(!report.learned_beats_identity);
    }

    #[test]
    fn diffusion_decreases_energy() {
        let s = Sheaf::identity(4, 1, vec![(0, 1), (1, 2), (2, 3)]).unwrap();
        let mut x = vec![3.0, -1.0, 2.0, 0.0];
        let e0 = s.energy(&x);
        for _ in 0..200 {
            x = s.diffuse(&x, 0.1);
        }
        assert!(s.energy(&x) < 0.01 * e0);
        // mass (mean) preserved by identity-sheaf diffusion on a connected graph
        assert!((x.iter().sum::<f64>() - 4.0).abs() < 1e-9);
    }
}
