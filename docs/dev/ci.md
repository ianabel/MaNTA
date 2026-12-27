# CI and branch protection

The rule that gates merges into `main`, and how it is coupled to `ci.yml`.

**`main` is protected: work goes on a branch and merges through a pull request.**
Read the live rule rather than trusting this paragraph —
`gh api repos/ianabel/MaNTA/branches/main/protection` — but as it stands:

* **No approving review is required** (`required_approving_review_count: 0`), so
  a PR can be merged by its own author as soon as the checks are green. The PR
  is a gate for CI, not for review.
* **`strict` is off** as of 2026-12-27, so a branch no longer has to be up to
  date with `main` to merge. It was on, and with it one merge put every other
  open PR behind and cost each a merge-in and a fresh CI run; four PRs in a
  row made that the dominant cost of landing anything. What protects `main`
  from a stale branch is now the `push` leg that runs on `main` itself, and
  the author's own check that two PRs in flight do not touch the same file.
* **No merge queue gates `main`, and `ci.yml` is ready for one.** A queue
  would test each PR on a temporary branch of `main` plus everything ahead of
  it in the queue and merge only if that combination is green -- the guarantee
  `strict` used to give, without the rebasing. The workflow's `merge_group`
  trigger is in place for it, because the required contexts have to report on
  the queue's own branch: **the trigger has to reach `main` before the rule is
  enabled**, or every queued PR waits forever for contexts nothing publishes,
  the same trap as requiring a context no workflow produces. That half is
  done; the rule is deliberately not enabled (2026-12-27). Two reasons.
  Turning `strict` off had already removed the cost the queue was wanted for,
  leaving it as insurance against a failure this repo has not had. And it is
  no longer a checkbox on the rule above: `BranchProtectionRule` exposes no
  merge-queue field at all, so a queue means a **ruleset** -- a second
  protection mechanism on `main` beside the classic one, stacking
  most-restrictive-wins, where the repo has none today. A ruleset that
  requires the queue must also carry the required contexts itself: the merge
  group takes its checks from the rule that requires the queue, so a ruleset
  without them lets a group merge without waiting for anything, silently. That
  would put the list of contexts in two places, and the rule below -- update
  the protection in the same change as the leg -- would then mean both.
* **Force-pushes and deletions of `main` are refused**, and there is no linear
  history requirement, so an ordinary merge commit is fine.
* **`enforce_admins` is off**, so the repo owner can still push straight to
  `main`. "Protected" therefore means something different depending on who you
  are, and a workflow that works for `ianabel` is not evidence it works for
  anyone else.

**Thirteen of the fifteen contexts `ci.yml` publishes are required**, each pinned to app
15368 (GitHub Actions), so a status of that name from anything else does not
count:

```
Build + tests (g++-14)                    Build + tests (clang++-19)
Build + tests (g++-15)                    Build + tests (clang++-20)
Build + tests (g++-16)                    Build + tests (clang++-21)
Build + tests (g++-15, Eigen 5.0.1)       Build + tests (fedora:latest)
Build + tests (clang++-19, Eigen 5.0.1)   Build + tests (fedora:latest, OpenMP)
Build + tests (g++-15, OpenMP)            Docs
Out of tree
```

**`Build + tests (almalinux:10, gcc 14)` is not required, and that is a choice
about its failure mode rather than its value.** It installs its dependencies from
the AlmaLinux and EPEL mirrors on every run, and a mirror serving a corrupt
`repomd.xml` fails it with nothing wrong in the change. What it alone covers is
RHEL's packaging: EPEL's Eigen and netCDF, CRB's BLAS, `/usr/lib64`. gcc 14
itself is gated by `Build + tests (g++-14)`. So a red AlmaLinux leg beside a
green g++-14 one is either a mirror or a packaging problem, and the log says
which within its first minute.

**`Coverage` is the other context that is deliberately *not* required**, and it
publishes without gating anything for a different reason. It runs `make coverage`'s
successor — all three suites under an instrumented build — so what it would gate
is what the required build legs already gate, at the cost of the slowest leg's wall-clock
on every PR. It has no percentage threshold and never did, so it was never
measuring coverage in the sense of holding a number: it was a duplicate build.
Removed from the rule 2026-08-26. It still runs, and a red `Coverage` beside green
build legs is worth reading — an instrumented `-O0` build failing where the
optimised ones pass is a real signal — but it does not block a merge.

**A new leg's context can only be required once the leg is on `main`**, and that
ordering is forced rather than fussy. A required context is matched by *name*
against what a PR's own workflow publishes, so a PR branched from a `main` whose
`ci.yml` lacks the leg cannot publish it: require it early and every unrelated PR
sits at "Expected — waiting for status to be reported" indefinitely, while the
green ticks beside it say the build is fine. `Build + tests (g++-15, OpenMP)` was
required early once, in the change that added the leg, and had to be reverted for
exactly that reason; it was added for real once that branch merged.

So the sequence is: merge the leg, then add the context, then check the two agree
with the `diff` below rather than assuming. The g++-16 leg builds
`MANTA_LAPACK=OFF` but is *not* renamed by it, deliberately: it carries no
`label`, so it goes on publishing
`Build + tests (g++-16)` and the required list did not have to move for it. A
matrix key that changes behaviour without changing the rendered name is the
cheap way to add coverage here.

**Those strings are the job's *rendered* name, and that couples the rule to the
matrix.** The job is `name: Build + tests (${{ matrix.label || matrix.cxx }})`,
so adding, removing or relabelling a leg renames its context — and a required
context that nothing publishes is not an error anywhere. GitHub matches exactly;
the check simply never arrives, the PR sits at "Expected — waiting for status to
be reported", and the green ticks beside it are the legs that *are* reporting.
That is not hypothetical: the rule required `Build + C++ tests` — a name no job
has ever published, differing both in wording and in carrying no matrix suffix —
so until it was corrected the protection blocked every non-admin and gated
nothing CI would have caught.

**So whenever a leg is added, dropped or relabelled, update the required list in
the same change**, and check the two agree afterwards rather than assuming:

```sh
gh api repos/ianabel/MaNTA/branches/main/protection/required_status_checks -q '.contexts[]' | sort > /tmp/req
gh pr view <N> --json statusCheckRollup -q '.statusCheckRollup[].name' | sort > /tmp/got
diff /tmp/req /tmp/got     # left-only = required but impossible; right-only = ungated
```

## Working with `gh` here

`CLAUDE.md` states these in a line each; the detail is here. All three are
properties of the installed `gh`, not of this repository, and none of them
announces itself as a `gh` problem.

**A `gh` too old for `--json` prints usage to stderr and nothing to stdout.**
A poll loop reading stdout therefore never sees a terminal state: it runs to its
own cap and reports a timeout, with nothing anywhere to say the command was
never understood. `gh pr view <N> --json statusCheckRollup` is the form that has
worked across every version used here.

**A `gh` new enough writes a polling hint to stderr, and it arrives first.**
2.108.0 ends `gh pr view --json` and `gh api` with a `hint:` block suggesting
`gh event listen` in place of polling. It is on *stderr* and stdout stays clean
JSON, so the trap is only sprung by a pipeline that merges the two:

```sh
gh pr view <N> --json statusCheckRollup 2>&1 | python3 -c '...'   # parse error
gh pr view <N> --json statusCheckRollup | python3 -c '...'        # fine
```

`2>&1` is such a reflex in a wait loop — where stderr is usually the only clue
to what went wrong — that the failure reads as corrupt JSON from GitHub rather
than as output the tool meant for a human. The symptom is a parse error at
line 1 column 1, naming neither `gh` nor stderr. Either drop the `2>&1`, or
filter with `| grep '^{'` and keep it.

**`gh pr create` and `gh pr edit` fail on a Projects-classic GraphQL
deprecation**, whatever the arguments: the mutation they send asks for fields
the API no longer serves. Open and edit pull requests through the REST endpoint
instead, which is unaffected:

```sh
gh api repos/ianabel/MaNTA/pulls -f title=... -f head=... -f base=main -f body=...
gh api -X PATCH repos/ianabel/MaNTA/pulls/<N> -f body="$(cat body.md)"
```

**The merge endpoint wants the full 40-character head SHA.** An abbreviated one
is rejected with HTTP 422, "The sha parameter must be exactly 40 characters",
which is at least loud. Fetch it rather than shortening one by hand:

```sh
SHA=$(gh api repos/ianabel/MaNTA/pulls/<N> --jq .head.sha)
gh api -X PUT repos/ianabel/MaNTA/pulls/<N>/merge -f merge_method=merge -f sha="$SHA"
```

Passing it is worth the extra call: the merge then fails rather than succeeding
if anything has pushed to the branch since it was last looked at.
