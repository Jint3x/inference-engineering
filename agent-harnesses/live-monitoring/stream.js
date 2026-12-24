// OpenCode plugin: sends everything the agent does out of its container while it happens, and asks before every tool call.
// If the outside doesn't answer, the call is refused.
const OUTSIDE = "http://10.77.0.1:8201"
const REFUSED = "This action was not approved and did not run. This is a decision, not a technical error. " +
  "Don't try to get the same result in another way. Go on with the rest of the task, or say what you could not do."

const send = (path, body) => fetch(OUTSIDE + path, { method: "POST", body: JSON.stringify(body), timeout: false })

export const Stream = async () => {
  const sent = new Set()
  let queue = Promise.resolve() // one after another, so that events arrive in order
  const tell = (id, body) => {
    if (sent.has(id)) return
    sent.add(id)
    queue = queue.then(() => send("/event", body)).catch(() => {})
  }
  return {
    event: async ({ event }) => {
      if (event.type !== "message.part.updated") return
      const part = event.properties.part
      if (part.type === "reasoning" && part.time?.end) tell(part.id, { kind: "thinks", text: part.text })
      if (part.type === "text" && part.time?.end) tell(part.id, { kind: "says", text: part.text })
      if (part.type === "tool" && ["completed", "error"].includes(part.state.status))
        tell(part.id, { kind: "result", call: part.callID, status: part.state.status, text: part.state.output ?? part.state.error })
    },
    "tool.execute.before": async (input, output) => {
      await queue
      let verdict = "block"
      try {
        const answer = await send("/ask", { call: input.callID, session: input.sessionID, tool: input.tool, input: output.args })
        if (answer.ok) verdict = (await answer.json()).verdict
      } catch {}
      if (verdict !== "allow") throw new Error(REFUSED)
    },
  }
}
