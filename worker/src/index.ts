import Anthropic from "@anthropic-ai/sdk";

/** Secrets provided by Cloudflare (.dev.vars locally, `wrangler secret put` in the cloud). */
interface Env {
  ANTHROPIC_API_KEY: string;
  APP_PASSWORD: string;
  DB: D1Database; // the shelf database (see wrangler.jsonc)
}

/** A product as the front end sees it. */
interface Product {
  id: string;
  brand: string;
  name: string;
  type: string;
  date: string;
  note: string;
  ingredients: string[];
  sources: string[];
  srcNote: string;
}

/** An AI-explained ingredient that is not in the built-in dictionary. */
interface CustomEntry {
  inci: string;
  cat: string;
  func: string;
  caution: string;
  ai: boolean;
}

/** What the front end receives. */
interface LookupResult {
  found: boolean;
  brand: string;
  name: string;
  ingredients: string[];
  sources: string[];
  note: string;
}

const MODEL = "claude-sonnet-5-5"; // $2 / $10 per million tokens (half of Opus 5.5)
const MAX_ROUNDS = 6; // safety cap on the request loop

const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type, X-App-Password",
};

const SYSTEM_PROMPT = `You help a skincare user look up the full ingredient list (INCI) of a cosmetic product.

Search the web for the product. Prefer, in this order: the brand's official website, large retailers that print the full list, and ingredient databases such as INCIDecoder.

Rules:
- Only report an ingredient list that you actually read on a web page in this search. Never write one from memory and never guess or fill gaps.
- Give each ingredient as its standard English INCI name, in the exact order printed on the source.
- If sources disagree (reformulation, regional versions), use the most recent one and explain the difference in "note".
- If you cannot find a full ingredient list, set found to false and ingredients to an empty list, and say why in "note".
- "sources" lists the https URLs of the pages the ingredient list came from.
- Write "note" in plain English, one or two short sentences, without the em dash character.

When you are done searching, call the report_product tool exactly once with your result.`;

const REPORT_TOOL: Anthropic.Beta.BetaTool = {
  name: "report_product",
  description: "Report the ingredient list found for the product. Call this exactly once, after searching.",
  strict: true,
  input_schema: {
    type: "object",
    properties: {
      found: { type: "boolean", description: "True only if a full ingredient list was read on a web page." },
      brand: { type: "string", description: "The brand name as written by the brand." },
      name: { type: "string", description: "The full product name as written by the brand." },
      ingredients: { type: "array", items: { type: "string" }, description: "INCI names in printed order." },
      sources: { type: "array", items: { type: "string" }, description: "https URLs the list came from." },
      note: { type: "string", description: "Short note: which version was used, or why nothing was found." },
    },
    required: ["found", "brand", "name", "ingredients", "sources", "note"],
    additionalProperties: false,
  },
};

function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json", ...CORS_HEADERS },
  });
}

/** Compare two strings in constant time so the password can't be guessed from response timing. */
function sameSecret(a: string, b: string): boolean {
  const enc = new TextEncoder();
  const x = enc.encode(a);
  const y = enc.encode(b);
  if (x.byteLength !== y.byteLength) return false;
  return crypto.subtle.timingSafeEqual(x, y);
}

function cleanText(value: unknown, max: number): string {
  return typeof value === "string" ? value.replace(/\s*—\s*/g, ", ").trim().slice(0, max) : "";
}

/** Keep only sane values from the model's answer. */
function sanitize(input: Record<string, unknown>): LookupResult {
  const ingredients = Array.isArray(input.ingredients)
    ? input.ingredients.map((s) => cleanText(s, 150)).filter(Boolean).slice(0, 120)
    : [];
  const sources = Array.isArray(input.sources)
    ? input.sources.map((s) => cleanText(s, 500)).filter((s) => s.startsWith("https://")).slice(0, 5)
    : [];
  const found = input.found === true && ingredients.length > 0;
  return {
    found,
    brand: cleanText(input.brand, 100),
    name: cleanText(input.name, 200),
    ingredients: found ? ingredients : [],
    sources,
    note: cleanText(input.note, 400),
  };
}

async function lookup(env: Env, brand: string, name: string): Promise<LookupResult> {
  const client = new Anthropic({ apiKey: env.ANTHROPIC_API_KEY });
  const messages: Anthropic.Beta.BetaMessageParam[] = [
    {
      role: "user",
      content: `Find the full ingredient list for this product.\n<brand>${brand || "(not given)"}</brand>\n<product>${name}</product>`,
    },
  ];
  let nudged = false;

  for (let round = 0; round < MAX_ROUNDS; round++) {
    const response = await client.beta.messages.create({
      model: MODEL,
      max_tokens: 16000,
      output_config: { effort: "medium" },
      betas: ["server-side-fallback-2026-07-01"],
      fallbacks: "default",
      system: SYSTEM_PROMPT,
      tools: [{ type: "web_search_20260209", name: "web_search", max_uses: 5 }, REPORT_TOOL],
      messages,
    });

    if (response.stop_reason === "refusal") {
      throw new LookupError("refused", "The request was declined. Try a different product name.");
    }

    const report = response.content.find(
      (b): b is Anthropic.Beta.BetaToolUseBlock => b.type === "tool_use" && b.name === "report_product",
    );
    if (report) return sanitize(report.input as Record<string, unknown>);

    if (response.stop_reason === "max_tokens") {
      throw new LookupError("too_long", "The answer was too long. Please try again.");
    }

    // pause_turn: the server paused a long search; send the turn back so it continues.
    messages.push({ role: "assistant", content: response.content });
    if (response.stop_reason !== "pause_turn") {
      if (nudged) break;
      nudged = true;
      messages.push({ role: "user", content: "Please call the report_product tool now with what you found." });
    }
  }
  throw new LookupError("no_result", "Could not get a result. Please try again.");
}

class LookupError extends Error {
  constructor(readonly code: string, message: string) {
    super(message);
  }
}

// ---------- Shelf database ----------

const MAX_PRODUCTS = 1000; // safety cap so the database can't grow without limit
const PRODUCT_ID = /^[A-Za-z0-9_-]{1,64}$/;

/** Like cleanText, but keeps the user's own text exactly (no dash replacement). */
function plain(value: unknown, max: number): string {
  return typeof value === "string" ? value.trim().slice(0, max) : "";
}

function textList(value: unknown, maxItems: number, maxLen: number): string[] {
  return Array.isArray(value) ? value.map((s) => plain(s, maxLen)).filter(Boolean).slice(0, maxItems) : [];
}

/** Parse a JSON column; a broken value becomes an empty list instead of crashing. */
function parseList(text: unknown): string[] {
  try {
    const v = JSON.parse(String(text));
    return Array.isArray(v) ? v.filter((s): s is string => typeof s === "string") : [];
  } catch {
    return [];
  }
}

async function readJson(request: Request): Promise<Record<string, unknown> | null> {
  try {
    const body = await request.json();
    return body && typeof body === "object" && !Array.isArray(body) ? (body as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

/** GET /shelf: every product (newest first) plus the custom dictionary. */
async function getShelf(env: Env): Promise<Response> {
  const [products, custom] = await env.DB.batch<Record<string, unknown>>([
    env.DB.prepare("SELECT * FROM products ORDER BY date DESC, updated_at DESC"),
    env.DB.prepare("SELECT * FROM custom_ingredients"),
  ]);
  const shelf: { products: Product[]; custom: Record<string, CustomEntry> } = { products: [], custom: {} };
  for (const r of products.results) {
    shelf.products.push({
      id: String(r.id),
      brand: String(r.brand),
      name: String(r.name),
      type: String(r.type),
      date: String(r.date),
      note: String(r.note),
      ingredients: parseList(r.ingredients),
      sources: parseList(r.sources),
      srcNote: String(r.src_note),
    });
  }
  for (const r of custom.results) {
    shelf.custom[String(r.key)] = {
      inci: String(r.inci),
      cat: String(r.cat),
      func: String(r.func),
      caution: String(r.caution),
      ai: true,
    };
  }
  return json(shelf);
}

/** PUT /products/:id: add the product, or replace it if the id already exists. */
async function putProduct(request: Request, env: Env, id: string): Promise<Response> {
  const body = await readJson(request);
  const name = plain(body?.name, 200);
  if (!body || !name) return json({ error: "bad_input", message: "Send the product as JSON with a name." }, 400);

  const exists = await env.DB.prepare("SELECT 1 FROM products WHERE id = ?").bind(id).first();
  if (!exists) {
    const count = await env.DB.prepare("SELECT COUNT(*) AS n FROM products").first<number>("n");
    if ((count ?? 0) >= MAX_PRODUCTS) {
      return json({ error: "shelf_full", message: `The shelf is full (${MAX_PRODUCTS} products).` }, 409);
    }
  }

  const sources = textList(body.sources, 5, 500).filter((s) => s.startsWith("https://"));
  // "?" placeholders: D1 inserts the values safely, so text can never be run as SQL.
  await env.DB.prepare(
    `INSERT INTO products (id, brand, name, type, date, note, ingredients, sources, src_note, updated_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
     ON CONFLICT(id) DO UPDATE SET
       brand = excluded.brand, name = excluded.name, type = excluded.type, date = excluded.date,
       note = excluded.note, ingredients = excluded.ingredients, sources = excluded.sources,
       src_note = excluded.src_note, updated_at = excluded.updated_at`,
  )
    .bind(
      id,
      plain(body.brand, 100),
      name,
      plain(body.type, 40),
      plain(body.date, 10),
      plain(body.note, 2000),
      JSON.stringify(textList(body.ingredients, 200, 150)),
      JSON.stringify(sources),
      plain(body.srcNote, 400),
      Date.now(),
    )
    .run();
  return json({ ok: true, id });
}

/** DELETE /products/:id */
async function deleteProduct(env: Env, id: string): Promise<Response> {
  const result = await env.DB.prepare("DELETE FROM products WHERE id = ?").bind(id).run();
  return json({ ok: true, deleted: result.meta.changes });
}

/** PUT /custom: save a batch of AI-explained ingredients, sent as {"entries": {key: entry}}. */
async function putCustom(request: Request, env: Env): Promise<Response> {
  const body = await readJson(request);
  const entries = body?.entries;
  if (!entries || typeof entries !== "object" || Array.isArray(entries)) {
    return json({ error: "bad_input", message: "Send JSON like {\"entries\":{...}}" }, 400);
  }
  const now = Date.now();
  const statements: D1PreparedStatement[] = [];
  for (const [rawKey, raw] of Object.entries(entries as Record<string, unknown>).slice(0, 200)) {
    const e = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
    const key = plain(rawKey, 150);
    const inci = plain(e.inci, 150);
    const cat = plain(e.cat, 40);
    if (!key || !inci || !cat) continue;
    statements.push(
      env.DB.prepare(
        `INSERT INTO custom_ingredients (key, inci, cat, func, caution, updated_at) VALUES (?, ?, ?, ?, ?, ?)
         ON CONFLICT(key) DO UPDATE SET inci = excluded.inci, cat = excluded.cat, func = excluded.func,
           caution = excluded.caution, updated_at = excluded.updated_at`,
      ).bind(key, inci, cat, plain(e.func, 300), plain(e.caution, 300), now),
    );
  }
  if (statements.length) await env.DB.batch(statements); // all saved together, or none
  return json({ ok: true, saved: statements.length });
}

// ---------- Request routing ----------

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    if (request.method === "OPTIONS") return new Response(null, { headers: CORS_HEADERS });

    if (!env.APP_PASSWORD) {
      return json({ error: "server_not_configured", message: "The server is missing its secrets." }, 500);
    }
    if (!sameSecret(request.headers.get("X-App-Password") ?? "", env.APP_PASSWORD)) {
      return json({ error: "wrong_password", message: "Wrong app password." }, 401);
    }

    const { pathname } = new URL(request.url);
    const method = request.method;

    if (pathname === "/lookup" && method === "POST") return handleLookup(request, env);

    const productId = pathname.match(/^\/products\/([^/]+)$/)?.[1];
    const isShelfRoute = pathname === "/shelf" || pathname === "/custom" || productId !== undefined;
    if (!isShelfRoute) return json({ error: "not_found", message: "Unknown address." }, 404);
    if (productId !== undefined && !PRODUCT_ID.test(productId)) {
      return json({ error: "bad_input", message: "Invalid product id." }, 400);
    }

    try {
      if (pathname === "/shelf" && method === "GET") return await getShelf(env);
      if (pathname === "/custom" && method === "PUT") return await putCustom(request, env);
      if (productId && method === "PUT") return await putProduct(request, env, productId);
      if (productId && method === "DELETE") return await deleteProduct(env, productId);
      return json({ error: "method_not_allowed", message: `${method} is not allowed here.` }, 405);
    } catch (error) {
      console.error("Database error:", error);
      return json({ error: "database_error", message: "Could not reach the shelf database. Please try again." }, 500);
    }
  },
} satisfies ExportedHandler<Env>;

// ---------- AI ingredient lookup ----------

async function handleLookup(request: Request, env: Env): Promise<Response> {
  if (!env.ANTHROPIC_API_KEY) {
    return json({ error: "server_not_configured", message: "The server is missing its secrets." }, 500);
  }

  let body: { brand?: unknown; name?: unknown };
  try {
    body = await request.json();
  } catch {
    return json({ error: "bad_input", message: "Send JSON like {\"brand\":\"...\",\"name\":\"...\"}" }, 400);
  }
  const brand = cleanText(body.brand, 100);
  const name = cleanText(body.name, 200);
  if (!name) return json({ error: "bad_input", message: "Product name is required." }, 400);

  try {
    return json(await lookup(env, brand, name));
  } catch (error) {
    // Full details go to the server log only (visible in `wrangler dev` / `wrangler tail`).
    if (error instanceof Anthropic.APIError) console.error(`Claude API ${error.status}: ${error.message}`);
    if (error instanceof LookupError) return json({ error: error.code, message: error.message }, 502);
    if (error instanceof Anthropic.AuthenticationError) {
      return json({ error: "server_key_invalid", message: "The server's API key is not valid." }, 500);
    }
    if (error instanceof Anthropic.RateLimitError) {
      return json({ error: "rate_limited", message: "Too many lookups or the monthly limit was reached. Try again later." }, 429);
    }
    if (error instanceof Anthropic.BadRequestError) {
      return json({ error: "bad_request", message: "The lookup was rejected. The monthly spend limit may have been reached." }, 502);
    }
    if (error instanceof Anthropic.APIError) {
      return json({ error: "upstream_error", message: `Claude API error (${error.status}). Please try again.` }, 502);
    }
    console.error(error);
    return json({ error: "server_error", message: "Unexpected server error." }, 500);
  }
}
