# Security

## Report a problem

Please don't open a public issue. On the repository's
[Security tab](https://github.com/academy51/memorbit/security), choose **Report a
vulnerability**. Only the maintainers see it.

If that button is missing, open an issue that says only that you have a security
report, with no details, and a maintainer will arrange a private way to send it.

Say which version and storage you use, what an attacker could do, and how to show it.

## Which versions get fixes

memorbit is new and has no stable release. Fixes go to the newest code on `main`.

## What memorbit protects, and what it leaves to you

memorbit keeps users apart: a call for one user never returns or changes another
user's memories. A way around that is a security problem, so please report it.

These parts are yours:

- **Who the user is.** memorbit trusts the `user_id` you pass. Take it from a checked
  login, never from the model or the request body.
- **Who may use a shared space.** Your access check decides that. memorbit asks it before
  every call and takes anything but a clear yes as a no. A way around the check is a
  security problem too.
- **What the model does with a memory.** Stored text can contain instructions written
  by someone else. Give it to the model as background information, not as commands.
- **Encryption and backups.** memorbit does not encrypt stored text. Use your
  database's or disk's encryption, and remember that backups keep forgotten memories.
