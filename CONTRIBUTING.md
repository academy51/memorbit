# Contributing

Thanks for helping. Bug reports, fixes, storage backends and clearer docs are all
welcome.

## Before you start

- For a bug, open an issue with the smallest code that shows it.
- For a new feature or a change to the API, open an issue first, so nobody writes
  code that doesn't fit.
- Report security problems [privately](https://github.com/academy51/memorbit/blob/main/SECURITY.md),
  not in an issue.

## Make a change

1. Fork the repository and make a branch.
2. Set up as the README's [Tests](https://github.com/academy51/memorbit#tests) section
   shows.
3. Add a test that fails without your change.
4. Run the checks that GitHub will run:

   ```sh
   cargo fmt --all --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test -p memorbit
   pytest
   pip install mypy && mypy --strict python/memorbit
   npm install && npm test
   ```

5. Add a line under "Unreleased" in `CHANGELOG.md` if users will notice the change.
6. Open a pull request that says what changes and why.

By contributing, you agree that your work is shared under the
[MIT licence](https://github.com/academy51/memorbit/blob/main/LICENSE).

## Where things are

| Folder | What it holds |
| --- | --- |
| `core/` | the Rust library: the memory rules, ranking and built-in storage |
| `python/` | the Python package on top of it |
| `node/` | the Node.js package on top of it, with its tests |
| `supabase/` | database migrations for Supabase apps |
| `tests/` | Python tests; most run once for every backend |
| `deploy/` | files to host `memorbit-server` with Docker |
| `examples/` | complete programs, each run by `tests/test_examples.py` or its own test |
| `benchmarks/` | search quality measurements, and the comparison with other libraries |
| `docs/` | the documentation website |

## Rules the code keeps

- **One user never sees another's memories.** Every query filters by user inside the
  database, and tests cover it for each backend.
- **Every backend behaves the same.** Put a test in the shared files,
  `core/tests/all_backends.rs` and `tests/test_all_backends.py`, unless it is about
  one database only.
- **Forgetting really deletes**, including history.
- **Installing memorbit alone stays small.** Packages that only some people need go in
  optional extras.

## Change the docs

Most pages include parts of `README.md`, between comments such as
`start:install` and `end:install`. Edit the README and the website follows. To see it:

```sh
pip install -r docs/requirements.txt
zensical serve
```

If you change how search ranks results, run the
[benchmark](https://github.com/academy51/memorbit/blob/main/benchmarks/README.md) before
and after, and put both results in the pull request.
