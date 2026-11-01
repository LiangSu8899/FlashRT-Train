# Working in this repository

For anyone, human or automated, making changes here. The rules are in
[CONTRIBUTING.md](CONTRIBUTING.md); this page is the short form plus the
habits that keep long-running work from drifting.

1. **Read first**: `docs/ARCHITECTURE.md`, `docs/EQUIVALENCE.md`, `docs/ROADMAP.md`.
   Work on the milestone that is next in the roadmap unless told otherwise.
2. **A change is done when its gate passes**, not when it compiles or when a
   number looks better. Bitwise or sigma-level, with the yardstick measured on
   the same batch; same-window A/B for speed. Write the gate output into the
   commit or PR.
3. **Confirm the experiment before interpreting the result.** Check which
   target and which pipeline actually ran, that no fallback fired, and that the
   device was free. A "not built" or "fell back" failure looks exactly like a
   real one.
4. **One variable at a time.** When a gate fails, bisect by tier: step → region
   → kernel. Do not change two things and attribute the effect to one.
5. **Shared machines**: check the device before timing, never stop someone
   else's process, build with `-j 2`, keep scratch out of the repository.
6. **Nothing private enters the repository**: no internal paths, hostnames,
   credentials, private checkpoints or private model variants. Public π0.5
   checkpoints only.
7. **Say what was not done.** A milestone with an untested path is reported
   with the path named, not rounded up to "done".
