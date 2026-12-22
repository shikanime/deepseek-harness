/** Reasoning replay stripping is opt-in per route and applies to the outgoing wire payload. */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { Context } from '@deepseek-ai/cordis'
import LlmRuntime, { createUserMessage } from '@deepseek-ai/dsh-llm'
import * as LlmPiAi from '@deepseek-ai/dsh-llm-pi-ai'
import { stripReasoningReplay } from '../src/adapter.ts'
import { assemble } from './assemble.ts'
import { closeMockServers, mockServer, textEvents } from './mock-server.ts'

afterEach(async () => {
  await closeMockServers()
  vi.unstubAllEnvs()
})

describe('stripReasoningReplay', () => {
  it('drops every reasoning replay field from assistant messages', () => {
    const payload = {
      model: 'test-model',
      messages: [
        { role: 'user', content: 'hi' },
        {
          role: 'assistant',
          content: 'ok',
          reasoning_content: 'trace',
          reasoning: 'trace',
          reasoning_text: 'trace',
          reasoning_details: [{ type: 'reasoning.encrypted', data: 'x' }],
          reasoning_opaque: 'opaque',
        },
        { role: 'user', content: 'reply ok' },
      ],
    }
    const result = stripReasoningReplay(payload) as typeof payload
    expect(result).toBe(payload)
    expect(result.messages[1]).toEqual({ role: 'assistant', content: 'ok' })
  })

  it('leaves other roles untouched', () => {
    const fields = {
      reasoning_content: 'trace',
      reasoning: 'trace',
      reasoning_text: 'trace',
      reasoning_details: [{ type: 'reasoning.encrypted', data: 'x' }],
      reasoning_opaque: 'opaque',
    }
    const payload = {
      messages: [
        { role: 'user', content: 'hi', ...fields },
        { role: 'tool', content: 'result', ...fields },
      ],
    }
    stripReasoningReplay(payload)
    expect(payload.messages).toEqual([
      { role: 'user', content: 'hi', ...fields },
      { role: 'tool', content: 'result', ...fields },
    ])
  })

  it('passes through payloads without messages', () => {
    expect(stripReasoningReplay(null)).toBeNull()
    expect(stripReasoningReplay({ model: 'x' })).toEqual({ model: 'x' })
  })
})

interface ReasoningCase {
  field: string
  delta: Record<string, unknown>
  value: unknown
}

const reasoningCases: ReasoningCase[] = [
  { field: 'reasoning_content', delta: { reasoning_content: 'trace' }, value: 'trace' },
  { field: 'reasoning', delta: { reasoning: 'trace' }, value: 'trace' },
  { field: 'reasoning_text', delta: { reasoning_text: 'trace' }, value: 'trace' },
  {
    field: 'reasoning_details',
    delta: { reasoning_details: [{ type: 'reasoning.encrypted', data: 'encrypted' }] },
    value: [{ type: 'reasoning.encrypted', data: 'encrypted' }],
  },
  { field: 'reasoning_opaque', delta: { reasoning_opaque: 'opaque' }, value: 'opaque' },
]

/** Replay one streamed reasoning field into a second request and return its wire assistant message. */
async function replayedAssistant(
  delta: Record<string, unknown>,
  enabled?: boolean,
): Promise<Record<string, unknown>> {
  vi.stubEnv('STRIP_REASONING_TEST_KEY', 'fixture-key')
  const firstEvents = [
    JSON.stringify({ choices: [{ index: 0, delta: { role: 'assistant', content: 'answer', ...delta }, finish_reason: null }] }),
    JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 3, completion_tokens: 1 } }),
    '[DONE]',
  ]
  const server = await mockServer([{ events: firstEvents }, { events: textEvents }])
  const ctx = new Context()
  try {
    await ctx.plugin(LlmRuntime)
    await ctx.plugin(LlmPiAi, { providers: { gateway: {
      api: 'openai-completions',
      baseURL: server.url,
      apiKeyEnv: 'STRIP_REASONING_TEST_KEY',
      transport: 'sse',
      models: [{ id: 'model' }],
      ...enabled === undefined ? {} : { stripReasoningReplay: enabled },
    } } })
    const prompt = createUserMessage({ source: { kind: 'user' }, content: [{ type: 'text', text: 'hi' }] })
    const options = { provider: 'gateway', model: 'model' }
    const first = await assemble(ctx, { ...options, messages: [prompt] })
    expect(first.finish).toEqual({ kind: 'stop' })
    const second = await assemble(ctx, { ...options, messages: [prompt, first.message, prompt] })
    expect(second.finish).toEqual({ kind: 'stop' })
    expect(server.requests).toHaveLength(2)
    const request = server.requests[1] as { messages?: Record<string, unknown>[] }
    const assistant = request.messages?.find(message => message.role === 'assistant')
    if (assistant === undefined) throw new Error('Expected a replayed assistant message')
    return assistant
  } finally {
    await ctx.fiber.dispose()
  }
}

describe('profile wiring', () => {
  it.each(reasoningCases)('strips $field only when enabled', async ({ field, delta, value }) => {
    for (const enabled of [undefined, false] as const) {
      const assistant = await replayedAssistant(delta, enabled)
      expect(assistant).toHaveProperty(field)
      expect(assistant[field]).toEqual(value)
    }
    const assistant = await replayedAssistant(delta, true)
    expect(assistant).not.toHaveProperty(field)
    expect(assistant).toMatchObject({ role: 'assistant', content: 'answer' })
  })
})
