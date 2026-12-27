# CONTRACT — sheaf-laplacian-learn

- Zero dependencies; edition 2021; rust-version 1.70; MIT.
- Deterministic: seeded RNG only, no wall clock, no HashMap iteration
  order in any output path. Same inputs -> same outputs, any arch.
- Refusal over fabrication: invalid inputs and un-certifiable claims
  return errors / explicit cannot-certify states, never silent numbers.
- Claims discipline: measured != proved. Asymptotic or paper claims are
  attributed; finite-size measurements are labelled with their size.
- API stability: 0.1.x may break; certificates' semantics (what a
  returned value guarantees) will not silently weaken.
