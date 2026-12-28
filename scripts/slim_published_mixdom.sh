#!/bin/bash
# Rewrite the history of the PUBLISHED mirror evoldoers/tkf-mixdom to drop
# python/experiments/, which is 400 MB of benchmark result files and now
# ships as a release asset instead (see stage_clean_drop.sh and
# REPRODUCTION_MANIFEST.md).
#
#   scripts/slim_published_mixdom.sh            # rewrite and verify, no push
#   scripts/slim_published_mixdom.sh --push     # force-push main and tags
#
# This rewrites PUBLIC history. What that costs, stated plainly:
#
#   * every existing clone of evoldoers/tkf-mixdom breaks and must be
#     re-cloned; `git pull` will not recover;
#   * the submodule pin in evoldoers/tkfdp names a commit that will no
#     longer exist, so --push repins it in the same run;
#   * all six release tags are ancestors of main, so rewriting main alone
#     would shrink nothing: the tagged commits would keep the old trees
#     reachable. The tags are rewritten too. Each GitHub release keeps its
#     name, body and uploaded assets, which are stored separately from git
#     and are what people actually download; only the auto-generated
#     "Source code" tarballs change, because they are generated from the
#     tag's tree.
#
# The dev repository ${REPO_OWNER}/tkf-mixdom is NOT touched. It holds the real
# history, experiments included.
set -euo pipefail

PUSH=0
[ "${1:-}" = "--push" ] && PUSH=1

OWNER=${OWNER:-evoldoers}
REPO=https://github.com/$OWNER/tkf-mixdom.git
WORK=${WORK:-$(mktemp -d)}/tkf-mixdom-slim
BUDGET_MB=${BUDGET_MB:-10}

command -v git-filter-repo >/dev/null \
  || { echo "ERROR: need git-filter-repo (brew install git-filter-repo)" >&2; exit 1; }

echo "==> mirror-cloning $REPO"
rm -rf "$WORK"
git clone --quiet --mirror "$REPO" "$WORK"
cd "$WORK"

before_mb=$(du -sm . | cut -f1)
before_main=$(git rev-parse main)
before_files=$(git ls-tree -r --name-only main | grep -vc '^python/experiments/' || true)
echo "    before: ${before_mb} MB, $(git rev-list --count main) commits, $(git tag | wc -l) tags"

echo "==> removing python/experiments/ from all history"
git filter-repo --force --path python/experiments --invert-paths >/dev/null
git reflog expire --expire=now --all
git gc --prune=now --quiet

after_mb=$(du -sm . | cut -f1)
echo "    after:  ${after_mb} MB, $(git rev-list --count main) commits, $(git tag | wc -l) tags"

# ---- verification, before anything is pushed -------------------------------

echo "==> verifying"

left=$(git rev-list --objects --all \
       | git cat-file --batch-check='%(objecttype) %(objectname) %(rest)' \
       | awk '$1=="blob" && $3 ~ /^python\/experiments\// ' | wc -l | tr -d ' ')
[ "$left" = "0" ] || { echo "FATAL: $left experiments blobs survive" >&2; exit 1; }
echo "    no python/experiments blob remains in any reachable history"

# Every non-experiments path at main must have survived untouched.
after_files=$(git ls-tree -r --name-only main | wc -l | tr -d ' ')
[ "$before_files" = "$after_files" ] \
  || { echo "FATAL: main had $before_files non-experiments files, now $after_files" >&2; exit 1; }
echo "    all $after_files non-experiments files at main survived"

# Every tag must still exist and must resolve.
for t in $(git tag); do
  git rev-parse -q --verify "$t^{commit}" >/dev/null \
    || { echo "FATAL: tag $t does not resolve" >&2; exit 1; }
done
echo "    all $(git tag | wc -l | tr -d ' ') tags resolve"

[ "$after_mb" -le "$BUDGET_MB" ] \
  || { echo "FATAL: ${after_mb} MB exceeds the ${BUDGET_MB} MB budget" >&2; exit 1; }

new_main=$(git rev-parse main)
echo
echo "=== ref map (old -> new) ==="
cat filter-repo/ref-map
echo
echo "=== the submodule pin in $OWNER/tkfdp ==="
pinned=$(gh api "repos/$OWNER/tkfdp/contents/math-paper/tkf-mixdom" --jq .sha 2>/dev/null || echo "")
if [ -n "$pinned" ]; then
  mapped=$(awk -v p="$pinned" '$1==p {print $2}' filter-repo/commit-map)
  echo "    pinned $pinned"
  echo "    maps to ${mapped:-<NOT IN MAP>}"
  [ -n "$mapped" ] || { echo "FATAL: the pinned commit is not in the commit map" >&2; exit 1; }
else
  echo "    (could not read the pin; check gh auth)"
fi

if [ "$PUSH" != 1 ]; then
  echo
  echo "Dry run. Nothing was pushed. Mirror left at:"
  echo "  $WORK"
  echo "Re-run with --push to force-push main and the rewritten tags."
  exit 0
fi

# ---- push -----------------------------------------------------------------

echo
echo "==> force-pushing main and tags to $OWNER/tkf-mixdom"
git remote add origin "$REPO" 2>/dev/null || git remote set-url origin "$REPO"
git push --force origin "refs/heads/main:refs/heads/main"
git push --force origin "refs/tags/*:refs/tags/*"
echo "    main is now $new_main"

echo "==> repinning $OWNER/tkfdp submodule"
CLONE=$(mktemp -d)/tkfdp
git clone --quiet "https://github.com/$OWNER/tkfdp.git" "$CLONE"
git -C "$CLONE" update-index --cacheinfo 160000,"$new_main",math-paper/tkf-mixdom
if git -C "$CLONE" diff --cached --quiet; then
  echo "    (already pinned there)"
else
  git -C "$CLONE" commit -q -m "Re-pin tkf-mixdom after the history rewrite that dropped experiments/" \
    -m "Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>"
  git -C "$CLONE" push -q origin HEAD:main
  echo "    repinned to ${new_main:0:9} and pushed"
fi

echo
echo "==> done. Existing clones of $OWNER/tkf-mixdom must be re-cloned."
echo "    Check the releases still list their assets:"
echo "      gh release list --repo $OWNER/tkf-mixdom"
