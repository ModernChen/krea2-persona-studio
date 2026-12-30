"""ComfyUI custom node patching Colab proxy %2F -> / decoding on /userdata routes.

Google Colab's built-in port proxy (output.serve_kernel_port_as_window) decodes
URL-encoded '%2F' into '/', turning '/userdata/workflows%2Ffoo.json' into
'/userdata/workflows/foo.json', which causes ComfyUI's stock '/userdata/{file}'
route to return 404. This lightweight route patch safely maps two-segment paths
to the same user directory with strict path traversal protection.
"""

import os
from aiohttp import web
import folder_paths
from server import PromptServer

routes = PromptServer.instance.routes
BASE = os.path.abspath(os.path.join(folder_paths.get_user_directory(), "default"))


def _resolve_safe_path(req: web.Request) -> str:
    sub = req.match_info["sub"]
    fname = req.match_info["file"]
    resolved = os.path.abspath(os.path.join(BASE, sub, fname))
    if not resolved.startswith(BASE + os.sep):
        raise web.HTTPForbidden(text="Invalid userdata path")
    return resolved


@routes.get("/userdata/{sub}/{file}")
async def _userdata_get(req: web.Request) -> web.StreamResponse:
    path = _resolve_safe_path(req)
    if not os.path.isfile(path):
        return web.Response(status=404)
    return web.FileResponse(path)


@routes.post("/userdata/{sub}/{file}")
async def _userdata_post(req: web.Request) -> web.Response:
    path = _resolve_safe_path(req)
    if os.path.exists(path) and req.query.get("overwrite", "true") == "false":
        return web.Response(status=409, text="File already exists")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(await req.read())
    rel = os.path.relpath(path, BASE).replace(os.sep, "/")
    if req.query.get("full_info", "false") == "true":
        st = os.stat(path)
        return web.json_response({"path": rel, "size": st.st_size, "modified": st.st_mtime})
    return web.json_response(rel)


@routes.delete("/userdata/{sub}/{file}")
async def _userdata_delete(req: web.Request) -> web.Response:
    path = _resolve_safe_path(req)
    if not os.path.isfile(path):
        return web.Response(status=404)
    os.remove(path)
    return web.Response(status=204)


NODE_CLASS_MAPPINGS = {}
