import { afterEach, describe, expect, it, vi } from "vitest";
import worker from "../src/index";

const TEST_ENV = {
  PATH_PREFIX: "/beta-test",
  ORIGIN_SECRET: "shared-origin-secret",
  BETA_ROUTES_JSON: JSON.stringify([
    { key: "sk-vtrino-user0", user: "member-0", origin: "https://beta-w0.hadronml.com" },
    { key: "sk-vtrino-user1", user: "beta-tester", origin: "https://beta-w1.hadronml.com" },
  ]),
} as Env;

describe("vtrino-beta-gateway", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("rejects missing or invalid API keys with 401", async () => {
    const r1 = await worker.fetch(
      new Request("https://api.hadronml.com/beta-test/v1/models"),
      TEST_ENV,
    );
    expect(r1.status).toBe(401);

    const r2 = await worker.fetch(
      new Request("https://api.hadronml.com/beta-test/v1/models", {
        headers: { Authorization: "Bearer wrong-key" },
      }),
      TEST_ENV,
    );
    expect(r2.status).toBe(401);
  });

  it("blocks internal diagnostic paths with 404", async () => {
    const res = await worker.fetch(
      new Request("https://api.hadronml.com/beta-test/v1/vtrino/stats", {
        headers: { Authorization: "Bearer sk-vtrino-user0" },
      }),
      TEST_ENV,
    );
    expect(res.status).toBe(404);
  });

  it("routes each user key strictly to their dedicated GPU worker with origin secret", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input instanceof URL ? input.toString() : input.url;
      const headers = new Headers(init?.headers);
      expect(headers.get("X-Vtrino-Origin-Secret")).toBe("shared-origin-secret");
      return new Response(JSON.stringify({ routed_to: url }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    });

    const r0 = await worker.fetch(
      new Request("https://api.hadronml.com/beta-test/v1/chat/completions", {
        method: "POST",
        headers: {
          Authorization: "Bearer sk-vtrino-user0",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ model: "Vtrino-V1-Flash", messages: [] }),
      }),
      TEST_ENV,
    );
    expect(r0.status).toBe(200);
    expect(await r0.json()).toEqual({ routed_to: "https://beta-w0.hadronml.com/v1/chat/completions" });

    const r1 = await worker.fetch(
      new Request("https://api.hadronml.com/beta-test/v1/messages", {
        method: "POST",
        headers: {
          "x-api-key": "sk-vtrino-user1",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ model: "Vtrino-V1-Flash", messages: [] }),
      }),
      TEST_ENV,
    );
    expect(r1.status).toBe(200);
    expect(await r1.json()).toEqual({ routed_to: "https://beta-w1.hadronml.com/v1/messages" });
    expect(fetchSpy).toHaveBeenCalledTimes(2);
  });

  it("answers CORS preflight OPTIONS with 204", async () => {
    const res = await worker.fetch(
      new Request("https://api.hadronml.com/beta-test/v1/chat/completions", { method: "OPTIONS" }),
      TEST_ENV,
    );
    expect(res.status).toBe(204);
    expect(res.headers.get("Access-Control-Allow-Origin")).toBe("*");
  });
});
