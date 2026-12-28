# Host it for claude.ai and ChatGPT

`memorbit-mcp` runs on your own computer, so apps on the web and on a phone can't
reach it. `memorbit-server` is the same connector as a server that you host. Several
people can use one server. Each signs in with an account they already have, such as
Google, and reaches only their own memories.

You need:

- a machine or hosting service with a public `https://` address on the usual port, 443
- an identity provider that supports OpenID Connect, such as Google, Microsoft Entra ID,
  Okta, Auth0 or Keycloak. GitHub accounts don't support it.

## 1. Register with the identity provider

With Google, open [Clients](https://console.developers.google.com/auth/clients) in the
Google Auth Platform and create a client of the type **Web application**. As the
**Authorized redirect URI**, enter your server's address with `/callback`:

```
https://memory.example.com/callback
```

Copy the client ID and the client secret. Google shows the secret only once.

Other providers ask for the same address and give you the same two values. You also need
the provider's *issuer*, which is `https://accounts.google.com` for Google. For Microsoft
use your own tenant, `https://login.microsoftonline.com/<tenant id>/v2.0`. The shared
`common` address won't work.

## 2. Start the server

On a machine with Docker, where ports 80 and 443 are free and your domain name already
points to it:

```sh
git clone https://github.com/academy51/memorbit && cd memorbit/deploy
cp example.env .env   # then fill it in
docker compose up -d
```

This builds memorbit, which takes a few minutes, and starts it behind
[Caddy](https://caddyserver.com), which gets the certificate for `https://`. The
memories go in a SQLite file in the Docker volume `memories`. Back it up.

`https://memory.example.com/health` answers `ok` when it runs.

**On a hosting service** that runs containers, use the `Dockerfile` in the main folder
and set the variables below. Many services delete a container's files on each restart, so
use a database URL there. The server listens on the port in `PORT`, or 8000.

**Without Docker**, install it and put a reverse proxy with `https://` in front:

```sh
pip install "memorbit[server] @ git+https://github.com/academy51/memorbit"
memorbit-server   # listens on 127.0.0.1:8000
```

| Variable | Meaning |
| --- | --- |
| `MEMORBIT_URL` | the public address, `https://memory.example.com`, with nothing after it. The compose file makes it from `MEMORBIT_DOMAIN` |
| `MEMORBIT_SECRET` | at least 32 random characters, for example from `openssl rand -hex 32` |
| `MEMORBIT_OIDC_ISSUER` | the identity provider |
| `MEMORBIT_OIDC_CLIENT_ID`, `MEMORBIT_OIDC_CLIENT_SECRET` | what the provider gave you |
| `MEMORBIT_ALLOW` | who may sign in, see below |
| `MEMORBIT_STORE` | a SQLite file on a lasting disk, or a database URL from [Storage](storage.md) |
| `MEMORBIT_EMBEDDER` | `local` to also [search by meaning](search.md), with a small model on the server. It is downloaded at the start, 57 MB, and again after each restart that deletes files. To keep it, point `MEMORBIT_MODELS` to a folder on a lasting disk, as the compose file does |

## 3. Choose who may sign in

`MEMORBIT_ALLOW` takes a list with commas:

| Entry | Lets in |
| --- | --- |
| `ann@gmail.com` | that address, if the provider says it is verified |
| `@example.com` | verified addresses in that domain. With Google, only accounts of that Google Workspace |
| `*` | everyone who has an account with the provider. With Google that is anyone at all |

Microsoft doesn't say whether an address is verified, so use `*` there, and choose who
may use the app in Entra ID.

## 4. Connect your apps

The connector's address is your server's with `/mcp`:

```
https://memory.example.com/mcp
```

**Claude:** under [Customize > Connectors](https://claude.ai/customize/connectors),
choose **Add custom connector** and enter the address. If it asks for the OAuth client,
pick **Register automatically**. On Team and Enterprise plans an owner adds it for the
organization first. Then choose **Connect**, sign in, and use it in the web, desktop and
phone apps.

**ChatGPT:** on the web, open **Plugins**, choose **+** and **Add custom MCP server**,
enter the address and pick OAuth. In December 2026
[OpenAI's help page](https://help.openai.com/en/articles/12584461-connecting-custom-mcp-servers-in-chatgpt)
allows this on Business, Enterprise and Edu plans. On Pro, ChatGPT can only read, so it
can search memories but not save any. ChatGPT's phone apps can't use custom servers.

**Claude Code:** `claude mcp add --transport http memorbit https://memory.example.com/mcp`,
then `/mcp` to sign in.

To try it, say "Remember that I prefer small commits", start a new chat and ask "What do
you remember about me?".

## Good to know

- **Before the sign-in**, a page names the app and the place that the memories go to.
  Any app can register, so continue only if you started this yourself.
- **To remove someone**, take them off the list and start the server again
  (`docker compose up -d` does that). Their access
  ends at once, and their memories stay until you call
  `memory.forget_user(user_id=...)`.
- **If an account is closed at the provider** but still fits the list, for example under
  `@example.com`, the person can use the server until they next have to sign in. That is
  at most 30 days after they last did.
- **To sign everyone out**, change `MEMORBIT_SECRET`. There is no way to end one
  connected app's access by itself.
- **A person's `user_id`** is the issuer, `#`, and the provider's id for them, such as
  `https://accounts.google.com#1234567890`. Email addresses aren't used, because they can
  pass to someone else. If you change the provider, everyone starts with no memories.
- **You can read everyone's memories**, because you run the database. Tell the people who
  use your server.
- **It has no limit on requests or on memories per person**, so let in only people you
  trust, or add limits in the proxy.
- **Several copies** can run side by side with one database and the same settings.
- Search matches words only, unless you set `MEMORBIT_EMBEDDER`. For a model of your own
  or another store, run your own app: `create_app(memory, Settings.from_environment())`, both from `memorbit.server`.

This was tested with the sign-in code of the official MCP client and with a separate
OpenID Connect provider on one machine. It was not yet tried with claude.ai, ChatGPT,
Google or Microsoft themselves.
