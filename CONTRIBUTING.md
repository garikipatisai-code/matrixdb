# Contributing

Thanks for contributing to matrixdb.

## Workflow
- Fork the repo and open a pull request against `main`.
- Keep changes focused; include tests/evidence for behavior changes.
- Use DCO sign-off on commits: `git commit -s -m "..."`.

## Build and test
```sh
# Build
./build_all.sh

# Tests
./run_tests.sh

# Tests with sanitizers (ASan/UBSan)
SAN=1 ./run_tests.sh
```

## Pull request checklist
- [ ] Build passes locally.
- [ ] Relevant tests/checks pass; include command output in PR.
- [ ] Docs updated if behavior or flags changed.
- [ ] No secrets, credentials, tokens, or private data added.
- [ ] No binaries, datasets, or large generated artifacts committed.
- [ ] License header/notice preserved where applicable.

## Reporting issues
- Use GitHub Issues with a minimal repro. Do not post secrets.
