import { createHash, timingSafeEqual } from "node:crypto";

interface BetaRoute {
  key: string;
  user: string;
  origin: string;
}

const ALLOWED_GET = new Set(["/health", "/v1/models"]);
const ALLOWED_POST = new Set(["/v1/chat/completions", "/v1/messages"]);

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Authorization, Content-Type, x-api-key, anthropic-version",
  "Access-Control-Max-Age": "86400",
};

function sha256Bytes(value: string): Uint8Array {
  return new Uint8Array(createHash("sha256").update(value, "utf8").digest());
}

function constantTimeEquals(a: string, b: string): boolean {
  return timingSafeEqual(sha256Bytes(a), sha256Bytes(b));
}

function extractApiKey(request: Request): string | null {
  const auth = request.headers.get("Authorization");
  if (auth) {
    const match = /^Bearer\s+(.+)$/i.exec(auth.trim());
    if (match?.[1]) {
      return match[1].trim();
    }
  }
  const anthropicKey = request.headers.get("x-api-key");
  if (anthropicKey?.trim()) {
    return anthropicKey.trim();
  }
  return null;
}

function parseRoutes(raw: string): BetaRoute[] {
  const parsed: unknown = JSON.parse(raw);
  if (!Array.isArray(parsed)) {
    throw new Error("BETA_ROUTES_JSON must be a JSON array");
  }
  const routes: BetaRoute[] = [];
  for (const item of parsed) {
    if (
      typeof item === "object" &&
      item !== null &&
      typeof (item as Record<string, unknown>).key === "string" &&
      typeof (item as Record<string, unknown>).user === "string" &&
      typeof (item as Record<string, unknown>).origin === "string"
    ) {
      const r = item as BetaRoute;
      routes.push({
        key: r.key,
        user: r.user,
        origin: r.origin.replace(/\/+$/, ""),
      });
    }
  }
  return routes;
}

function matchRoute(apiKey: string, routes: BetaRoute[]): BetaRoute | null {
  let matched: BetaRoute | null = null;
  for (const route of routes) {
    if (constantTimeEquals(apiKey, route.key)) {
      matched = route;
    }
  }
  return matched;
}

function jsonError(path: string, status: number, kind: string, message: string): Response {
  const body =
    path === "/v1/messages"
      ? { type: "error", error: { type: kind, message } }
      : { error: { message, type: kind, code: status } };
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...CORS_HEADERS,
    },
  });
}

function stripPrefix(pathname: string, prefix: string): string | null {
  const normalized = prefix.replace(/\/+$/, "");
  if (!normalized) {
    return pathname;
  }
  if (pathname === normalized) {
    return "/";
  }
  if (pathname.startsWith(`${normalized}/`)) {
    return pathname.slice(normalized.length);
  }
  return null;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const startedAt = Date.now();
    const url = new URL(request.url);
    const prefix = env.PATH_PREFIX || "/beta-test";
    const subPath = stripPrefix(url.pathname, prefix);

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    if (subPath === null) {
      return jsonError(url.pathname, 404, "not_found", "not found");
    }

    const allowed =
      (request.method === "GET" && ALLOWED_GET.has(subPath)) ||
      (request.method === "POST" && ALLOWED_POST.has(subPath));
    if (!allowed) {
      return jsonError(subPath, 404, "not_found", "not found");
    }

    const apiKey = extractApiKey(request);
    if (!apiKey) {
      return jsonError(subPath, 401, "authentication_error", "missing API key");
    }

    if (!env.BETA_ROUTES_JSON || !env.ORIGIN_SECRET) {
      console.error(JSON.stringify({ event: "beta_config_error", path: subPath }));
      return jsonError(subPath, 503, "server_error", "gateway is not configured");
    }

    let routes: BetaRoute[];
    try {
      routes = parseRoutes(env.BETA_ROUTES_JSON);
    } catch (err) {
      console.error(
        JSON.stringify({
          event: "beta_routes_parse_error",
          error: err instanceof Error ? err.message : String(err),
        }),
      );
      return jsonError(subPath, 503, "server_error", "invalid gateway routing table");
    }

    const route = matchRoute(apiKey, routes);
    if (!route) {
      console.log(
        JSON.stringify({
          event: "beta_auth_denied",
          method: request.method,
          path: subPath,
          duration_ms: Date.now() - startedAt,
        }),
      );
      return jsonError(subPath, 401, "authentication_error", "invalid API key");
    }

    const upstreamUrl = `${route.origin}${subPath}`;
    const upstreamHeaders = new Headers();
    const contentType = request.headers.get("Content-Type");
    if (contentType) {
      upstreamHeaders.set("Content-Type", contentType);
    }
    const contentLength = request.headers.get("Content-Length");
    if (contentLength) {
      upstreamHeaders.set("Content-Length", contentLength);
    }
    upstreamHeaders.set("X-Vtrino-Origin-Secret", env.ORIGIN_SECRET);

    try {
      const init: RequestInit = {
        method: request.method,
        headers: upstreamHeaders,
      };
      if (request.method === "POST" && request.body) {
        init.body = request.body;
      }

      const upstreamResp = await fetch(upstreamUrl, init);
      const outHeaders = new Headers(upstreamResp.headers);
      for (const [k, v] of Object.entries(CORS_HEADERS)) {
        outHeaders.set(k, v);
      }

      console.log(
        JSON.stringify({
          event: "beta_proxy",
          user: route.user,
          method: request.method,
          path: subPath,
          status: upstreamResp.status,
          duration_ms: Date.now() - startedAt,
        }),
      );

      return new Response(upstreamResp.body, {
        status: upstreamResp.status,
        headers: outHeaders,
      });
    } catch (err) {
      console.error(
        JSON.stringify({
          event: "beta_upstream_error",
          user: route.user,
          method: request.method,
          path: subPath,
          error: err instanceof Error ? err.message : String(err),
          duration_ms: Date.now() - startedAt,
        }),
      );
      return jsonError(subPath, 502, "bad_gateway", "assigned GPU worker is unreachable");
    }
  },
} satisfies ExportedHandler<Env>;
