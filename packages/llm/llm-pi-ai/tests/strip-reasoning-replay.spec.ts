/** Replayed plain-text reasoning must not reach OpenAI-compatible upstreams:
 * strict schemas — albert, mistral, DeepSeek itself — reject it with 422. */
import { describe, expect, it } from 'vitest'
import { stripReasoningReplay } from '../src/adapter.ts'

describe('stripReasoningReplay', () => {
  it('drops plain-text reasoning fields from assistant messages', () => {
    const payload = {
      model: 'deepseek/deepseek-flash-latest',
      messages: [
        { role: 'user', content: 'hi' },
        { role: 'assistant', content: 'ok', reasoning_content: 'trace', reasoning: 'trace', reasoning_text: 'trace' },
        { role: 'user', content: 'reply ok' },
      ],
    }
    const result = stripReasoningReplay(payload) as typeof payload
    expect(result.messages[1]).toEqual({ role: 'assistant', content: 'ok' })
  })

  it('keeps encrypted replay state and other roles untouched', () => {
    const assistant = { role: 'assistant', content: 'ok', reasoning_details: [{ type: 'reasoning.encrypted', data: 'x' }], reasoning_opaque: 'opaque' }
    const payload = {
      messages: [
        assistant,
        { role: 'user', content: 'hi', reasoning_content: 'nonsense' },
        { role: 'tool', content: 'result', reasoning_content: 'nonsense' },
      ],
    }
    stripReasoningReplay(payload)
    expect(assistant.reasoning_details).toBeDefined()
    expect(assistant.reasoning_opaque).toBe('opaque')
    expect((payload.messages[1] as Record<string, unknown>).reasoning_content).toBe('nonsense')
    expect((payload.messages[2] as Record<string, unknown>).reasoning_content).toBe('nonsense')
  })

  it('passes through payloads without messages', () => {
    expect(stripReasoningReplay(null)).toBeNull()
    expect(stripReasoningReplay({ model: 'x' })).toEqual({ model: 'x' })
  })
})
