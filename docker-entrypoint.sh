#!/bin/sh
# Работаем от имени владельца папки data: готовые клипы принадлежат вам, а не root, и ничего настраивать не нужно.
set -e
uid=$(stat -c %u /data)
gid=$(stat -c %g /data)
if [ "$(id -u)" = 0 ] && [ "$uid" != 0 ]; then
    exec setpriv --reuid="$uid" --regid="$gid" --clear-groups --no-new-privs "$@"
fi
exec "$@"
