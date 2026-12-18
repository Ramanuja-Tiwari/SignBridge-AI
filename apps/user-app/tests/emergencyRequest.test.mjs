import { afterEach, beforeEach, test } from 'node:test'
import assert from 'node:assert/strict'
import {
  EmergencyRequest, advanceStatus, appendPreset, presets, sendDraft, sessionStatus,
} from '../src/emergencyRequest.ts'

const originalFetch = globalThis.fetch
const storageDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage')
const citizen = 'test_citizen'
const id = crypto.randomUUID()
const receipt = (status = 'waiting', text = null) => ({
  session_id: id, citizen_id: citizen, initial_message: text, status,
})
const reply = (data, status = 201) => Response.json(data, { status })
const noop = () => {}
let stored, calls, respond

beforeEach(() => {
  stored = null
  calls = []
  Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, value: {
    getItem: () => stored,
    setItem: (_, value) => { stored = value },
    removeItem: () => { stored = null },
  } })
  respond = () => reply(receipt())
  globalThis.fetch = async (url, init) => {
    calls.push({ url, key: init.headers['Idempotency-Key'], body: JSON.parse(init.body) })
    return respond()
  }
})

afterEach(() => {
  globalThis.fetch = originalFetch
  if (storageDescriptor) Object.defineProperty(globalThis, 'sessionStorage', storageDescriptor)
  else delete globalThis.sessionStorage
})

test('one tap with blank description works without browser media, GPS or AI', async () => {
  const client = new EmergencyRequest()
  const states = []
  await client.submit(citizen, '   ', state => states.push(state.phase))
  assert.deepEqual(states, ['sending', 'saved'])
  assert.deepEqual(calls[0].body, { citizen_id: citizen, initial_message: '' })
  assert.equal(client.state.target.sessionId, id)
  assert.match(calls[0].key, /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/)
})

test('repeated taps and a late manual join cannot replace an in-flight or saved SOS', async () => {
  const client = new EmergencyRequest()
  const first = client.submit(citizen, '', noop)
  client.reset(noop)
  client.join({ citizenId: citizen, sessionId: 'other' }, 'active', noop)
  await Promise.all([first, client.submit(citizen, '', noop)])
  await client.submit(citizen, '', noop)
  assert.equal(calls.length, 1)
  assert.equal(client.state.target.sessionId, id)
  client.reset(noop)
  await client.submit(citizen, '', noop)
  assert.notEqual(calls[0].key, calls[1].key)
})

test('lost acknowledgement freezes the identity, description and retry key', async () => {
  const client = new EmergencyRequest()
  respond = () => { throw new Error('lost') }
  await client.submit(citizen, '  demo  ', noop)
  assert.equal(client.state.phase, 'unknown')
  assert.equal(stored.includes('demo'), false)
  respond = () => reply(receipt('ended', 'demo'), 200)
  await client.submit('changed', 'different', noop)
  assert.deepEqual(calls[0], calls[1])
  assert.equal(client.state.status, 'ended')
  assert.deepEqual(JSON.parse(stored), { citizenId: citizen, sessionId: id })
  const restored = new EmergencyRequest()
  assert.equal(restored.state.target.sessionId, id)
  assert.equal(restored.state.status, undefined)
  assert.equal(calls.length, 2)
})

test('reload asks for missing text and retries only on explicit submission', async () => {
  respond = () => reply({}, 503)
  await new EmergencyRequest().submit(citizen, 'demo', noop)
  const client = new EmergencyRequest()
  assert.equal(client.state.pending.text, undefined)
  await client.submit(citizen, '', noop)
  assert.equal(calls.length, 1)
  respond = () => reply(receipt('active', 'demo'), 200)
  await client.submit('other', 'demo', noop)
  assert.deepEqual(calls[0], calls[1])
  assert.equal(client.state.status, 'active')
})

test('conflicts block another post until a deliberate reset', async () => {
  const client = new EmergencyRequest()
  respond = () => reply({}, 409)
  await client.submit(citizen, '', noop)
  await client.submit(citizen, '', noop)
  assert.equal(client.state.phase, 'conflict')
  assert.equal(calls.length, 1)
})

test('invalid text is never truncated and a definitive rejection permits correction', async () => {
  const client = new EmergencyRequest()
  await client.submit(citizen, 'a'.repeat(1001), noop)
  assert.equal(client.state.phase, 'rejected')
  assert.equal(calls.length, 0)
  respond = () => reply({}, 422)
  await client.submit(citizen, 'demo', noop)
  assert.equal(client.state.phase, 'rejected')
  respond = () => reply(receipt())
  await client.submit(citizen, '', noop)
  assert.equal(client.state.phase, 'saved')
})

test('malformed receipts, unrelated identities and errors never acknowledge a request', async () => {
  const client = new EmergencyRequest()
  for (const result of [new Response('invalid'), reply({}), reply({ ...receipt(), citizen_id: 'other' }),
    reply(receipt('invalid')), reply(receipt('active', 'different')), reply({}, 503), reply({}, 400)]) {
    respond = () => result
    await client.submit(citizen, '', noop)
    assert.equal(client.state.phase, 'unknown')
  }
  assert.equal(new Set(calls.map(call => call.key)).size, 1)
})

test('blocked session storage still permits SOS', async () => {
  Object.defineProperty(globalThis, 'sessionStorage', { get() { throw new Error('blocked') } })
  const client = new EmergencyRequest()
  await client.submit(citizen, '', noop)
  assert.equal(client.memoryOnly, true)
  assert.equal(client.state.phase, 'saved')
})

test('stale reads cannot regress activation, reopen ended sessions or switch targets', () => {
  assert.equal(advanceStatus('active', 'waiting'), 'active')
  assert.equal(advanceStatus('ended', 'active'), 'ended')
  assert.throws(() => sessionStatus(receipt(), { citizenId: citizen, sessionId: 'other' }))
})

test('presets append to typed text and send only through an open socket', () => {
  const sent = []
  const socket = { readyState: WebSocket.OPEN, send: value => sent.push(JSON.parse(value)) }
  const text = appendPreset('Test', presets[0])
  assert.equal(text, 'Test I need medical help')
  assert.equal(sendDraft(null, text), false)
  assert.equal(sendDraft({ ...socket, readyState: WebSocket.CLOSED }, text), false)
  assert.equal(sendDraft({ ...socket, send() { throw new Error('offline') } }, text), false)
  assert.deepEqual(sent, [])
  assert.equal(sendDraft(socket, text), true)
  assert.equal(sendDraft(socket, ' typed '), true)
  assert.deepEqual(sent, [{ text }, { text: 'typed' }])
})
