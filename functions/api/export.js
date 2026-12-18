export async function onRequestGet(context) {
  const { request, env } = context;
  const headers = { "Content-Type": "application/json; charset=utf-8" };
  if (!env.SURVEY_KV) {
    return new Response(JSON.stringify({ ok: false, error: "SURVEY_KV not bound" }), { status: 503, headers });
  }
  const url = new URL(request.url);
  const key = url.searchParams.get("key") || "";
  const expected = env.EXPORT_KEY || "nmi2026_blind_export";
  if (key !== expected) {
    return new Response(JSON.stringify({ ok: false, error: "Unauthorized" }), { status: 401, headers });
  }
  const list = await env.SURVEY_KV.list({ prefix: "resp_" });
  const results = [];
  for (const item of list.keys) {
    const val = await env.SURVEY_KV.get(item.name, { type: "json" });
    if (val) results.push(val);
  }
  return new Response(JSON.stringify({ ok: true, count: results.length, submissions: results }, null, 2), {
    status: 200,
    headers: {
      ...headers,
      "Content-Disposition": 'attachment; filename="tier3_all_responses.json"',
    },
  });
}
