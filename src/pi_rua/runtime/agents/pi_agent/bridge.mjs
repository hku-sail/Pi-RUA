/**
 * Pi Coding Agent 1.8.0 extension bridge to Pi-RUA's authenticated local HttpMcpServer.
 *
 * - Runs as an async extension factory awaited before session startup commits tools.
 * - Connects to PI_RUA_MCP_URL using Bearer auth (PI_RUA_MCP_TOKEN).
 * - Registers every MCP tool under `${PI_RUA_TOOL_PREFIX}${tool.name}`.
 * - Preserves multimodal (text + image) content AND `isError: true` via the
 *   `tool_result` hook without collapsing structured content into a thrown Error.
 * - Synchronously terminates the Pi agent turn on `stop_on_episode_ended` and
 *   `max_turns` inside Node before Pi can issue a raced extra LLM request.
 * - Enforces active tools on `session_start` as defense-in-depth alongside CLI flags.
 */

const MAX_TIMEOUT_MS = 2147483647;

function parseStringListEnv(raw) {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.filter((item) => typeof item === "string" && item.length > 0);
    }
  } catch {
    // Fall back to empty list on malformed env input.
  }
  return [];
}

function buildAbortSignal(parentSignal, timeoutMs) {
  const clampedMs = Math.max(1000, Math.min(Math.floor(timeoutMs), MAX_TIMEOUT_MS));
  const timeoutSignal =
    typeof AbortSignal.timeout === "function" ? AbortSignal.timeout(clampedMs) : undefined;
  if (parentSignal && timeoutSignal) {
    if (typeof AbortSignal.any === "function") {
      return AbortSignal.any([parentSignal, timeoutSignal]);
    }
    return parentSignal;
  }
  return parentSignal ?? timeoutSignal;
}

function normalizeMcpContent(rawContent) {
  if (!Array.isArray(rawContent) || rawContent.length === 0) {
    return [{ type: "text", text: "" }];
  }
  const normalized = [];
  for (const item of rawContent) {
    if (!item || typeof item !== "object") {
      normalized.push({ type: "text", text: String(item ?? "") });
      continue;
    }
    if (item.type === "text") {
      normalized.push({ type: "text", text: typeof item.text === "string" ? item.text : String(item.text ?? "") });
    } else if (item.type === "image" && typeof item.data === "string") {
      normalized.push({
        type: "image",
        data: item.data,
        mimeType: typeof item.mimeType === "string" && item.mimeType ? item.mimeType : "image/png",
      });
    } else {
      normalized.push({ type: "text", text: JSON.stringify(item) });
    }
  }
  return normalized.length > 0 ? normalized : [{ type: "text", text: "" }];
}

export function mappingReportsEnded(obj) {
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) {
    return false;
  }
  if (obj.call_ok !== undefined && obj.call_ok !== true) {
    return false;
  }
  if (obj.ended === true || obj.terminated === true || obj.truncated === true) {
    return true;
  }
  if (typeof obj.remaining_steps === "number" && obj.remaining_steps <= 0) {
    return true;
  }
  for (const key of ["state", "feedback", "episode", "obs"]) {
    const nested = obj[key];
    if (!nested || typeof nested !== "object" || Array.isArray(nested)) {
      continue;
    }
    if (nested.ended === true || nested.terminated === true || nested.truncated === true) {
      return true;
    }
    if (nested.stop_reason === "native_end") {
      return true;
    }
    if (typeof nested.remaining_steps === "number" && nested.remaining_steps <= 0) {
      return true;
    }
  }
  return false;
}

export function contentReportsEpisodeEnded(content) {
  if (!Array.isArray(content)) {
    return false;
  }
  for (const block of content) {
    if (!block || typeof block !== "object" || block.type !== "text" || typeof block.text !== "string") {
      continue;
    }
    const trimmed = block.text.trim();
    if (!trimmed.startsWith("{")) {
      continue;
    }
    try {
      const parsed = JSON.parse(trimmed);
      if (mappingReportsEnded(parsed)) {
        return true;
      }
    } catch {
      // Ignore non-JSON text blocks.
    }
  }
  return false;
}

export default async function piRuaMcpBridge(pi) {
  const mcpUrl = process.env.PI_RUA_MCP_URL;
  const mcpToken = process.env.PI_RUA_MCP_TOKEN || "";
  const toolPrefix = process.env.PI_RUA_TOOL_PREFIX || "mcp__pi_rua__";
  const timeoutSec = Number(process.env.PI_RUA_MCP_TIMEOUT_S || "10800");
  const timeoutMs = Number.isFinite(timeoutSec) && timeoutSec > 0 ? timeoutSec * 1000 : 10800 * 1000;
  const allowedNativeTools = parseStringListEnv(process.env.PI_RUA_ALLOWED_NATIVE_TOOLS);
  const stopOnEpisodeEnded = process.env.PI_RUA_STOP_ON_EPISODE_ENDED === "1";
  const maxTurnsRaw = Number(process.env.PI_RUA_MAX_TURNS || "0");
  const maxTurns = Number.isInteger(maxTurnsRaw) && maxTurnsRaw > 0 ? maxTurnsRaw : 0;
  const completionToolSet = new Set(
    parseStringListEnv(process.env.PI_RUA_COMPLETION_TOOLS).map((name) => name.toLowerCase()),
  );

  if (!mcpUrl) {
    throw new Error("pi_rua bridge requires PI_RUA_MCP_URL");
  }

  let nextRpcId = 1;
  let turnsCompleted = 0;
  let currentTurnEndedEpisode = false;
  let currentTurnAllTerminated = true;

  function buildHeaders() {
    const headers = {
      "Content-Type": "application/json",
      Accept: "application/json",
    };
    if (mcpToken) {
      headers.Authorization = `Bearer ${mcpToken}`;
    }
    return headers;
  }

  async function mcpCall(method, params, signal) {
    const id = nextRpcId++;
    const response = await fetch(mcpUrl, {
      method: "POST",
      headers: buildHeaders(),
      body: JSON.stringify({
        jsonrpc: "2.0",
        id,
        method,
        params: params ?? {},
      }),
      signal: buildAbortSignal(signal, timeoutMs),
    });

    if (!response.ok) {
      const text = await response.text().catch(() => "");
      throw new Error(`Pi-RUA MCP HTTP ${response.status} for ${method}: ${text || response.statusText}`);
    }

    const payload = await response.json();
    if (payload && typeof payload === "object" && payload.error) {
      const errMsg = payload.error.message || JSON.stringify(payload.error);
      throw new Error(`Pi-RUA MCP error (${payload.error.code ?? "unknown"}): ${errMsg}`);
    }
    return payload?.result;
  }

  async function mcpNotify(method, params) {
    try {
      await fetch(mcpUrl, {
        method: "POST",
        headers: buildHeaders(),
        body: JSON.stringify({
          jsonrpc: "2.0",
          method,
          params: params ?? {},
        }),
        signal: buildAbortSignal(undefined, Math.min(timeoutMs, 30000)),
      });
    } catch {
      // Best-effort JSON-RPC initialized notification.
    }
  }

  await mcpCall("initialize", {
    protocolVersion: "2024-11-05",
    capabilities: {},
    clientInfo: { name: "pi_rua_bridge", version: "1.0.0" },
  });
  await mcpNotify("notifications/initialized", {});

  const listed = await mcpCall("tools/list", {});
  const tools = Array.isArray(listed?.tools) ? listed.tools : [];
  const registeredMcpToolNames = [];

  for (const tool of tools) {
    if (!tool || typeof tool.name !== "string" || !tool.name) {
      continue;
    }
    const bareName = tool.name;
    const isCompletionTool = completionToolSet.has(bareName.toLowerCase());
    const wireName = `${toolPrefix}${bareName}`;
    const parameters =
      tool.inputSchema && typeof tool.inputSchema === "object"
        ? tool.inputSchema
        : { type: "object", properties: {} };

    registeredMcpToolNames.push(wireName);

    pi.registerTool({
      name: wireName,
      label: bareName,
      description: typeof tool.description === "string" ? tool.description : "",
      parameters,
      async execute(_toolCallId, params, signal) {
        const args = params && typeof params === "object" && !Array.isArray(params) ? params : {};
        const result = await mcpCall("tools/call", { name: bareName, arguments: args }, signal);
        const content = normalizeMcpContent(result?.content);
        const isError = Boolean(result?.isError);
        const endedByTool =
          stopOnEpisodeEnded && !isError && !isCompletionTool && contentReportsEpisodeEnded(content);
        const hitTurnLimit = maxTurns > 0 && !isCompletionTool && turnsCompleted + 1 >= maxTurns;
        const shouldTerminate = endedByTool || hitTurnLimit;
        if (endedByTool) {
          currentTurnEndedEpisode = true;
        }
        const details = {
          __pi_rua_mcp: true,
          __pi_rua_tool_name: bareName,
          __pi_rua_is_error: isError,
          __pi_rua_terminated: shouldTerminate,
        };
        if (result && typeof result._meta === "object" && result._meta !== null) {
          details._meta = result._meta;
        }
        if (shouldTerminate) {
          return { content, details, terminate: true };
        }
        return { content, details };
      },
    });
  }

  pi.on("turn_start", () => {
    currentTurnEndedEpisode = false;
    currentTurnAllTerminated = true;
  });

  // Preserve structured content and images while propagating MCP `isError: true`.
  pi.on("tool_result", (event) => {
    if (!event?.details || event.details.__pi_rua_terminated !== true) {
      currentTurnAllTerminated = false;
    }
    if (event?.details && event.details.__pi_rua_is_error === true) {
      return {
        isError: true,
        details: event.details,
      };
    }
    return undefined;
  });

  // Synchronously abort after multi-tool batches where not every tool set `terminate: true`.
  pi.on("turn_end", (event, ctx) => {
    turnsCompleted += 1;
    const hasToolResults = Array.isArray(event?.toolResults) && event.toolResults.length > 0;
    const needEpisodeAbort = stopOnEpisodeEnded && currentTurnEndedEpisode && !currentTurnAllTerminated;
    const needMaxTurnsAbort =
      maxTurns > 0 && turnsCompleted >= maxTurns && hasToolResults && !currentTurnAllTerminated;
    if ((needEpisodeAbort || needMaxTurnsAbort) && ctx && typeof ctx.abort === "function") {
      ctx.abort();
    }
  });

  // Enforce exact active tool loadout once the session has finished loading extensions.
  pi.on("session_start", () => {
    pi.setActiveTools([...allowedNativeTools, ...registeredMcpToolNames]);
  });
}
