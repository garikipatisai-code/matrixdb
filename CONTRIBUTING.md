# Contributing

Thanks for contributing to matrixdb.

## Workflow
- Fork the repo and open a pull request against `main`.
- Keep changes focused; include tests/evidence for behavior changes.
- Use DCO sign-off on commits: `git commit -s -m "..."`.

## Build and test
```sh
# Build
./scripts/build_all.sh

# Tests
./scripts/run_tests.sh

# Tests with sanitizers (ASan/UBSan)
SAN=1 ./scripts/run_tests.sh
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

## Contributor License Agreement (CLA)
- By submitting a contribution (code, docs, or other material), you agree to grant the maintainer a perpetual, worldwide, irrevocable license to use, modify, and relicense your contribution.
- This allows the maintainer to distribute the project under AGPL-3.0 and under separate commercial license terms (dual licensing).
- You confirm you have the right to grant this license for your contribution (original work, or authorized).
- If you cannot agree to these terms, do not submit a contribution; open an issue to discuss instead.

