# ndarray_metal

Minimal ndarray-like Array2<f32> for macOS backed by Metal via `objc2-metal`.

This crate focuses on a handful of ndarray patterns commonly used in small
ML demos and examples, not a full ndarray replacement.

## Features (subset)

- Types: `Axis`, `Array2<f32>` and `s!` slicing macro
- Constructors: `zeros`, `ones`, `from_shape_vec`, `from_shape_fn`
- Reductions: `mean_axis(Axis(0|1))`, `std_axis(Axis(0|1), ddof)`
- Shape ops: `shape()`, `insert_axis(Axis)` (no-op for returned reductions)
- Views: `row(i).to_owned()`
- Slicing: `slice(s![.., ..] | s![i, ..] | s![.., j] | s![i, j])`

## Example

```rust
use ndarray_metal::{s, Axis, Array2};

fn normalize(input: &Array2<f32>) -> Array2<f32> {
    let mean = input.mean_axis(Axis(1)).unwrap().insert_axis(Axis(1));
    let std = input.std_axis(Axis(1), 0.0).unwrap().insert_axis(Axis(1));
    // do something with mean/std ...
    mean // placeholder
}

fn init_embeddings(vocab_size: usize, embedding_dim: usize) -> Array2<f32> {
    Array2::from_shape_fn((vocab_size, embedding_dim), |(i, j)| {
        // toy initializer
        ((i + j) % 7) as f32 - 3.0
    })
}

fn simple_usage() {
    let z = Array2::zeros((2, 3));
    let o = Array2::ones((2, 3));
    let row0 = o.row(0).to_owned();
    let col1 = o.slice(s![.., 1]);
    let mean_rows = o.mean_axis(Axis(1)).unwrap();
    let std_rows = o.std_axis(Axis(1), 0.0).unwrap();
    let last = o.row(o.shape()[0] - 1).to_owned().insert_axis(Axis(0));
    let token_input = Array2::from_shape_vec((1, 3), vec![0.0, 1.0, 2.0]).unwrap();
}
```

## Requirements

- macOS with a working Metal device/driver (Apple Silicon or supported Intel).

## Install

Add to your `Cargo.toml`:

```toml
[dependencies]
ndarray_metal = { git = "https://github.com/<your-user>/ndarray_metal.git" }
```

Or once published to crates.io:

```toml
[dependencies]
ndarray_metal = "0.1"
```

## Local dev & tests

This crate executes Metal compute kernels, so tests require a macOS host with
Metal available.

```bash
cargo test
```

## Mapping from ndarray to ndarray_metal

- `Axis(0)` / `Axis(1)` supported
- `Array2<f32>::zeros/ones/from_shape_vec/from_shape_fn` supported
- `mean_axis`, `std_axis(ddof)` supported, returning shapes `(1, N)` or `(M, 1)`
- `insert_axis` is a no-op (results already have the “inserted” dim)
- `row(i).to_owned()` returns `(1, N)`
- `s!` supports `[.., ..]`, `[i, ..]`, `[.., j]`, `[i, j]`

## License

MIT © 2025 Rodrigo Gonzalez

## Uploading to GitHub

1. Create a GitHub repository named `ndarray_metal` under your account.
2. Add the remote and push:

```bash
git remote add origin git@github.com:<your-user>/ndarray_metal.git
git branch -M main
git push -u origin main
```

3. Optionally set the `repository` field in `Cargo.toml` to the HTTPS URL:

```toml
repository = "https://github.com/<your-user>/ndarray_metal"
```

4. (Optional) Publish to crates.io once ready:

```bash
cargo publish --dry-run
# then
cargo publish
```

