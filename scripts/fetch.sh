#!/bin/bash
# fetch.sh <list> <cache-dir>: every "file sha256 url" line of <list>, into
# <cache-dir>, hash-checked. A cached file whose hash does not match is
# fetched again, and a download lands in the cache only once its hash
# matches, so an interrupted one can never be mistaken for the file.
# A file named with a leading "?" is optional: if it cannot be had, fetch.sh
# says so, leaves no copy of it in the cache and goes on; whatever uses it
# checks that it is there (sface.sh's portraits).
set -euo pipefail
mkdir -p "$2"
grep -v '^#' "$1" | while read -r file sha url; do
	[ -n "$file" ] || continue
	optional=0
	if [ "${file#\?}" != "$file" ]; then optional=1 file=${file#\?}; fi
	dst="$2/$file"
	mkdir -p "$(dirname "$dst")"
	if [ -f "$dst" ] && echo "$sha  $dst" | sha256sum -c --status 2>/dev/null; then
		continue
	fi
	tmp="$dst.part"
	if ! curl -sfL --retry 3 -o "$tmp" "$url" ||
	   ! echo "$sha  $tmp" | sha256sum -c --status; then
		rm -f "$tmp"
		if [ $optional = 1 ]; then
			rm -f "$dst"
			echo "fetch.sh: $file from $url: download failed or sha256 mismatch; optional, left out" >&2
			continue
		fi
		echo "fetch.sh: $file from $url: download failed or sha256 mismatch" >&2
		exit 1
	fi
	mv "$tmp" "$dst"
done
