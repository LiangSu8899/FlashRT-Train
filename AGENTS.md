# Working in this repository

For anyone, human or automated, making changes here. The rules are in
[CONTRIBUTING.md](CONTRIBUTING.md); this page is the short form plus the
habits that keep long-running work from drifting.

1. **Read first**: `docs/ARCHITECTURE.md`, `docs/EQUIVALENCE.md`, `docs/ROADMAP.md`.
   Work on the milestone that is next in the roadmap unless told otherwise.
2. **A change is done when its equivalence is shown**, not when it compiles
   or when a number looks better. Bitwise changes have a check with a yes or
   no answer. Sigma-level changes have an assessment: the engine against the
   host next to the host against itself, on several batches
   (`docs/EQUIVALENCE.md`, "Reading a comparison"). Same-window A/B for
   speed. Write the output into the commit or PR.
3. **Judge a sigma-level result, do not just apply it.** A parameter beyond
   2 sigma is a reading, not a failure, and a clean count is not a proof.
   Before calling a difference an error, check that the host does not show
   the same against itself (`tools/sigma_assess.py`), whether it recurs on
   other batches, and which side is nearer the fp32 gradient. Before calling
   it noise, check that the engine's population is not beyond the host's own.
   Report what was measured and how it was read; if the document's method
   does not fit a case, say so instead of forcing the case into it.
4. **Confirm the experiment before interpreting the result.** Check which
   target and which pipeline actually ran, that no fallback fired, and that the
   device was free. A "not built" or "fell back" failure looks exactly like a
   real one.
5. **One variable at a time.** When a check fails or a lead recurs, bisect by
   tier: step → region → kernel. Do not change two things and attribute the effect to one.
6. **Shared machines**: check the device before timing, never stop someone
   else's process, build with `-j 2`, keep scratch out of the repository.
7. **Nothing private enters the repository**: no internal paths, hostnames,
   credentials, private checkpoints or private model variants. Public π0.5
   checkpoints only.
8. **Say what was not done.** A milestone with an untested path is reported
   with the path named, not rounded up to "done".
