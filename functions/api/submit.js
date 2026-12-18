export async function onRequestPost(context) {
  const { request, env } = context;
  const headers = { "Content-Type": "application/json; charset=utf-8" };
  try {
    if (!env.SURVEY_KV) {
      return new Response(
        JSON.stringify({ ok: false, error: "SURVEY_KV binding not configured yet" }),
        { status: 503, headers }
      );
    }
    const body = await request.json();
    const ts = new Date().toISOString().replace(/[:.]/g, "-");
    const rater = ((body && body.rater && body.rater.name) || "anon")
      .replace(/[^a-zA-Z0-9_\u4e00-\u9fa5-]/g, "_")
      .slice(0, 32);
    const id = `resp_${ts}_${rater}_${Math.random().toString(36).slice(2, 7)}`;
    await env.SURVEY_KV.put(id, JSON.stringify({
      id,
      received_at: new Date().toISOString(),
      payload: body,
    }));
    return new Response(JSON.stringify({ ok: true, id }), { status: 200, headers });
  } catch (err) {
    return new Response(JSON.stringify({ ok: false, error: String(err) }), { status: 500, headers });
  }
}
