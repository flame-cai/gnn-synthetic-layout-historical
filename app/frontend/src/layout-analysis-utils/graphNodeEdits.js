// Removing a node from the layout graph and putting it back (undo). Pure functions on the
// graph's arrays; they mutate their arguments in place, so callers can pass Vue-reactive
// state. Tested by graphNodeEdits.test.mjs (node graphNodeEdits.test.mjs).

const replaceKeys = (target, entries) => {
  for (const key of Object.keys(target)) delete target[key]
  Object.assign(target, entries)
}

/**
 * Remove the node at `index`: drop its incident edges, shift later edge endpoints and the
 * index-keyed `labels` down by one. Returns the record `restoreNode` needs.
 */
export function removeNode(nodes, edges, labels, index) {
  const node = nodes[index]
  const incident = []
  const kept = []
  for (const edge of edges) {
    if (edge.source === index || edge.target === index) {
      const nodeIsSource = edge.source === index
      incident.push({ edge: { ...edge }, other: nodes[nodeIsSource ? edge.target : edge.source], nodeIsSource })
    } else {
      kept.push(edge)
    }
  }
  nodes.splice(index, 1)
  edges.splice(0, edges.length, ...kept)
  for (const edge of edges) {
    if (edge.source > index) edge.source--
    if (edge.target > index) edge.target--
  }
  const label = Object.prototype.hasOwnProperty.call(labels, index) ? labels[index] : undefined
  const shifted = {}
  for (const key of Object.keys(labels)) {
    const i = parseInt(key, 10)
    if (i < index) shifted[i] = labels[key]
    else if (i > index) shifted[i - 1] = labels[key]
  }
  replaceKeys(labels, shifted)
  return { node, index, incident, label }
}

/**
 * Put a node removed by `removeNode` back at its old index (or at the end if the graph has
 * shrunk since), with its label and the incident edges whose other endpoint still exists.
 * Nodes are matched by `sameNode`, so edits made after the removal are respected. Returns
 * the index the node now has.
 */
export function restoreNode(nodes, edges, labels, record, sameNode = (a, b) => a === b) {
  const index = Math.min(record.index, nodes.length)
  nodes.splice(index, 0, record.node)
  for (const edge of edges) {
    if (edge.source >= index) edge.source++
    if (edge.target >= index) edge.target++
  }
  const shifted = {}
  for (const key of Object.keys(labels)) {
    const i = parseInt(key, 10)
    shifted[i >= index ? i + 1 : i] = labels[key]
  }
  if (record.label !== undefined) shifted[index] = record.label
  replaceKeys(labels, shifted)
  for (const { edge, other, nodeIsSource } of record.incident) {
    const otherIndex = nodes.findIndex((candidate) => sameNode(candidate, other))
    if (otherIndex < 0 || otherIndex === index) continue
    const source = nodeIsSource ? index : otherIndex
    const target = nodeIsSource ? otherIndex : index
    const exists = edges.some(
      (e) => (e.source === source && e.target === target) || (e.source === target && e.target === source)
    )
    if (!exists) edges.push({ ...edge, source, target })
  }
  return index
}
