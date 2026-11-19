// node src/layout-analysis-utils/graphNodeEdits.test.mjs  (from app/frontend)
import assert from 'node:assert/strict'
import { removeNode, restoreNode } from './graphNodeEdits.js'

const graph = () => {
  const nodes = [{ id: 'a' }, { id: 'b' }, { id: 'c' }, { id: 'd' }]
  const edges = [
    { source: 0, target: 1, label: 1 },
    { source: 1, target: 2, label: 1, modified: true },
    { source: 2, target: 3, label: 0 },
  ]
  const labels = { 0: 5, 1: 5, 2: 6, 3: 6 }
  return { nodes, edges, labels }
}
const ids = (nodes) => nodes.map((n) => n.id).join('')
const edgeSet = (nodes, edges) =>
  edges.map((e) => `${nodes[e.source].id}${nodes[e.target].id}:${e.label}${e.modified ? '*' : ''}`).sort().join(' ')

// remove then restore at once: the graph comes back exactly
{
  const g = graph()
  const before = [ids(g.nodes), edgeSet(g.nodes, g.edges), JSON.stringify(g.labels)]
  const record = removeNode(g.nodes, g.edges, g.labels, 1)
  assert.equal(ids(g.nodes), 'acd')
  assert.equal(edgeSet(g.nodes, g.edges), 'cd:0')
  assert.deepEqual(g.labels, { 0: 5, 1: 6, 2: 6 })
  assert.equal(restoreNode(g.nodes, g.edges, g.labels, record), 1)
  assert.deepEqual([ids(g.nodes), edgeSet(g.nodes, g.edges), JSON.stringify(g.labels)], before)
}

// restore after a later edit: the other endpoints are found by identity, a vanished one is skipped
{
  const g = graph()
  const record = removeNode(g.nodes, g.edges, g.labels, 1) // drops ab and bc
  removeNode(g.nodes, g.edges, g.labels, 0) // a is gone too; c, d move to 0, 1
  g.nodes.push({ id: 'e' })
  restoreNode(g.nodes, g.edges, g.labels, record)
  assert.equal(ids(g.nodes), 'cbde') // b back at its old index 1
  assert.equal(edgeSet(g.nodes, g.edges), 'bc:1* cd:0') // bc restored with its flags; ab skipped
  assert.equal(g.labels[1], 5) // b's label
  assert.equal(g.labels[0], 6) // c keeps its label
}

// the index is clamped when the graph shrank below it
{
  const g = graph()
  const record = removeNode(g.nodes, g.edges, g.labels, 3)
  removeNode(g.nodes, g.edges, g.labels, 2)
  removeNode(g.nodes, g.edges, g.labels, 1)
  assert.equal(restoreNode(g.nodes, g.edges, g.labels, record), 1)
  assert.equal(ids(g.nodes), 'ad')
}

// undoing an add removes that node, not the last one
{
  const g = graph()
  const added = { id: 'x' }
  g.nodes.splice(1, 0, added) // stands for a node added earlier, now at index 1
  for (const e of g.edges) {
    if (e.source >= 1) e.source++
    if (e.target >= 1) e.target++
  }
  g.nodes.push({ id: 'y' })
  removeNode(g.nodes, g.edges, g.labels, g.nodes.indexOf(added))
  assert.equal(ids(g.nodes), 'abcdy')
}
console.log('graphNodeEdits: all tests passed')
