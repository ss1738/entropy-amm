"""Release verification (read-only apart from writing EVIDENCE_SHA256SUMS when --write-manifest is given).

Checks: (1) historical v2.0.2 release files still match their recorded hashes; (2) the preserved historical kill-test
artifacts are unchanged; (3) the rebuilt bundle's members equal the working files, include the new macros, and the PDF
carries the corrected title; (4) every evidence tag cited in README/paper/RECORD has a completed metadata file;
(5) every repository path and module named in the reproduction blocks exists; (6) the evidence manifest is current.
Run: .venv/bin/python review/2026-12-02-kill-test/v2/verify_release.py [--write-manifest]"""
import gzip, hashlib, importlib.util, io, json, re, subprocess, sys, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
V2 = Path(__file__).resolve().parent
RES = V2 / "results"
fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


sha = lambda b: hashlib.sha256(b).hexdigest()

# (1) historical release
H = ROOT / "paper/historical/v2.0.2-release"
# arxiv_bundle.tar.gz and main.bbl are gitignored by name, so a clean checkout lacks them: report SKIP, not FAIL.
for line in (H / "SHA256SUMS").read_text().splitlines():
    h, name = line.split()
    if not (H / name).exists():
        print(f"SKIP historical {name} not present (gitignored; hash {h[:12]} recorded in SHA256SUMS)")
        continue
    check(sha((H / name).read_bytes()) == h, f"historical {name} matches SHA256SUMS ({h[:12]})")
if (H / "arxiv_bundle.tar.gz").exists():
    check(sha((H / "arxiv_bundle.tar.gz").read_bytes()) == "2de86200d23c99e77c4561161d2d095f57bcc4e271a057d797b34dbb1be6cfca",
          "historical bundle equals the v2.0.2 hash recorded in the release notes")
check(sha((H / "main.pdf").read_bytes()) == "13b35e71afa65e8fe26afc1d1d7b462333f05a8cf1f3c381b38f9e0a0d7585e0",
      "historical main.pdf equals the v2.0.2 hash recorded in the release notes")

# (2) preserved kill-test artifacts
for rel, h in {"sim/kill_test.py": "1369d9be5f7c5caa5e262a1f0465a5b4a87dc579bb1f31484a436df0f9e92f54",
               "results/kill_test_sprt.csv": "3e640d8583dc4d47eaefadc65599e6441e74222246c4bf6e0e6cdbe98e27478e",
               "results/kill_test_summary.csv": "71a46a5dd63c89418774093365a369743b4297407ea0803591721e8254ead44a"}.items():
    check(sha((ROOT / rel).read_bytes()) == h, f"preserved {rel} unchanged")

# (3) bundle
paper = ROOT / "paper"
have_bundle = (paper / "arxiv_bundle.tar.gz").exists() and (H / "arxiv_bundle.tar.gz").exists() and (paper / "main.bbl").exists()
nums = tex = ''
if have_bundle:
    with tarfile.open(paper / "arxiv_bundle.tar.gz") as tf:
        names = tf.getnames()
        with tarfile.open(H / "arxiv_bundle.tar.gz") as old_tf:
            old = old_tf.getnames()
            new_member = "generated/tables/impl_versions.tex"
            check(sorted(names) == sorted(old + [new_member]) and [n for n in names if n != new_member] == old,
                  f"bundle has the {len(old)} historical members in the same order plus {new_member} ({len(names)} total)")
        for n in names:
            check(tf.extractfile(n).read() == (paper / n).read_bytes(), f"bundle member {n} equals paper/{n}")
        nums = tf.extractfile("generated/numbers.tex").read().decode()
        tex = tf.extractfile("main.tex").read().decode()
else:
    print('SKIP bundle checks: arxiv_bundle.tar.gz / main.bbl are gitignored and absent here; rebuild per paper/RELEASE_NOTES_scope_corrected.txt')
    nums = (paper / 'generated/numbers.tex').read_text(); tex = (paper / 'main.tex').read_text()
check("nKillVerifPhi" in nums and "nKillCartelPhi" in nums, "numbers.tex has the kill-test macros")
check("Disrupting Learned Collusion" in tex and "Breaking Algorithmic" not in tex, "main.tex has the corrected title")
txt = subprocess.run(["pdftotext", "-f", "1", "-l", "1", str(paper / "main.pdf"), "-"], capture_output=True, text=True).stdout
txt = " ".join(txt.split())
check("Disrupting Learned Collusion" in txt and "not an established equilibrium" in txt, "rendered page 1 shows title and scoped abstract")

# (4) evidence tags
docs = {n: (ROOT / n).read_text() for n in ("README.md", "paper/main.tex", "review/2026-12-02-kill-test/v2/RECORD.md",
                                            "docs/MATH_SPEC.md")}
tags = set()
for t in docs.values():
    tags |= set(re.findall(r"--tag\s+(\S+)", t))
for tag in sorted(tags):
    mp = RES / f"{tag}_meta.json"
    ok = mp.exists() and json.loads(mp.read_text()).get("status") == "completed"
    check(ok, f"evidence tag {tag}: metadata present and status completed")
    check((RES / f"{tag}_seeds.csv.gz").exists(), f"  {tag}: per-seed rows committed as {tag}_seeds.csv.gz")
    if ok and (RES / f"{tag}_seeds.csv.gz").exists():
        m = json.loads(mp.read_text())
        if "all_valid_rows_have_exactly_H_rewards" in m:
            check(m["all_valid_rows_have_exactly_H_rewards"] and m["rows_rejected"] == 0,
                  f"  {tag}: exactly {m['reward_count_required']} rewards on every valid row, {m['rows_rejected']} rejected")

# (5) paths and modules named in reproduction blocks
missing = []
for name, t in docs.items():
    if name == "docs/MATH_SPEC.md" and False:
        continue
    for p in set(re.findall(r"(?<![\w/.])(review/2026-12-02-kill-test/[\w./\-]+?\.(?:py|md|json|csv|patch|txt|out))", t)):
        if not (ROOT / p).exists():
            missing.append((name, p))
for name, t in docs.items():
    for m in set(re.findall(r"-m (sim\.[a-z_0-9]+)", t)):
        if importlib.util.find_spec(m) is None and not (ROOT / (m.replace(".", "/") + ".py")).exists():
            missing.append((name, m))
check(not missing, f"every review path and sim module named in README, paper, MATH_SPEC and RECORD exists {missing or ''}")
for p in ("paper/main.tex", "README.md"):
    t = docs[p]
    for need in ("test_harness.py", "run_probe.py", "verifiable_gap.py"):
        check(need in t, f"{p} names {need} in its reproduction commands")

# (7) v1.0.0 / v2.0.2 labelling and the outbox drafts
tex = (paper / "main.tex").read_text()
for need in ("at v1.0.0 (single coordinator)", "Test suites at v1.0.0", "tab:versions", "implementation\\_metrics\\_v2.json", "v2.0.2 threshold committee"):
    check(need in tex, f"paper/main.tex labels versions: contains {need!r}")
vt = (paper / "generated/tables/impl_versions.tex").read_text()
check("40{,}965" in vt and "15{,}155" in vt and "142 ms" in vt and "78 ms" in vt and "106" in vt and "81" in vt,
      "version table keeps circuit size, proving time, gas and tests for both versions")
v2 = json.loads((ROOT / "results/implementation_metrics_v2.json").read_text())
check(v2["_provenance"]["transcribed"] is True and v2["tests"]["total"] == 106, "v2 metrics file is marked transcribed, 106 tests")
for name, must in {"outbox/x_thread.txt": ("tabular", "exploration", "not an equilibrium", "Gaussian", "uniform"),
                   "outbox/ethresearch_post.md": ("tabular", "exploration", "not an equilibrium", "Gaussian", "discrete uniform")}.items():
    pth = ROOT / name
    if pth.exists():  # local-only drafts (outbox/ is excluded via .git/info/exclude)
        t = pth.read_text()
        check(all(m in t for m in must) and "\u2014" not in t, f"{name} carries the scoped claims, no em dash")
        if name.endswith("x_thread.txt"):
            body = [b.split("\n", 1)[1].replace("https://github.com/ss1738/entropy-amm", "x" * 23) for b in t.strip().split("\n\n")]
            check(all(len(b) <= 280 for b in body), f"every tweet within 280 characters ({max(len(b) for b in body)} max)")
    else:
        print(f"SKIP {name} not present (local-only draft)")

# (6) manifest. Committed evidence = everything in results/ except the raw per-seed CSVs (committed gzipped) and
# the files this script regenerates. The uncompressed content hash of each .gz is recorded too.
skip = ("EVIDENCE_SHA256SUMS", "verify_release.out")
files = sorted(p for p in RES.iterdir() if p.is_file() and p.name not in skip and not p.name.endswith("_seeds.csv"))
files += [V2 / n for n in ("harness.py", "run_probe.py", "verifiable_gap.py", "test_harness.py", "compare_historical.py",
                           "verify_release.py", "RECORD.md", "doc_corrections.patch")]
files += [ROOT / "results/implementation_metrics_v2.json"]
manifest = "".join(f"{sha(p.read_bytes())}  {p.relative_to(ROOT)}\n" for p in files if p.exists())
for p in sorted(RES.glob("*_seeds.csv.gz")):
    manifest += f"{sha(gzip.decompress(p.read_bytes()))}  {p.relative_to(ROOT).with_suffix('')}  (uncompressed)\n"
    raw = p.with_suffix("")
    if raw.exists():
        check(raw.read_bytes() == gzip.decompress(p.read_bytes()), f"raw {raw.name} equals its committed .gz")
mp = RES / "EVIDENCE_SHA256SUMS"
if "--write-manifest" in sys.argv:
    mp.write_text(manifest)
    print(f"wrote manifest with {manifest.count(chr(10))} entries")
else:
    check(mp.exists() and mp.read_text() == manifest, "EVIDENCE_SHA256SUMS is current")
print(f"\n{'ALL CHECKS PASSED' if not fails else str(len(fails)) + ' CHECKS FAILED'}")
sys.exit(1 if fails else 0)
