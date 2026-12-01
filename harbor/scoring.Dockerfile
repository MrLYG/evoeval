# EvoEval's own evaluation image (Docker Hub evoeval/evoeval:latest, pushed 2024-03-28),
# with a shell as entry point so that a sandbox can run commands in it.
FROM evoeval/evoeval@sha256:47479ef7f0cc830659c99cae75cd03ba898773ca4643d54f27995bbd8d25dc7c
ENTRYPOINT []
CMD ["sleep", "infinity"]
