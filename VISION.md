


- Python exposes the public API to Python users, but all the work is in Rust.
- Adds and queries run in O(k D M B lnN) time (or better), where k is the number of neighbors,
  D is the dimension of the input, M is the dimension of the output, B is the number of
  items in the add or query batch, and N is the number of observations in the store so far.
  