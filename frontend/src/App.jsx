import { useState, useEffect, useMemo } from 'react'
import UploadBox from './UploadBox'
import GroundTruthBox from './GroundTruthBox'
import './App.css'

const createEmptySelection = () => ({
  mode: 'file',
  datasets: [],
  hasDescriptions: false,
  hasSemantics: false,
  groundTruths: [],
})

const datasetExtension = (name = '') => {
  const idx = name.lastIndexOf('.')
  const ext = idx >= 0 ? name.substring(idx + 1).toLowerCase() : ''
  return ext === 'json' ? 'json' : 'csv'
}

const normalizeIntegratedData = (data) => {
  if (data === null || data === undefined) return ''
  return typeof data === 'string' ? data : JSON.stringify(data, null, 2)
}

const readFileAsText = (file) =>
  new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(reader.result || '')
    reader.onerror = () => reject(reader.error)
    reader.readAsText(file)
  })

const splitCsvLine = (line = '') => {
  const values = []
  let current = ''
  let inQuotes = false

  for (let i = 0; i < line.length; i += 1) {
    const char = line[i]
    const next = line[i + 1]

    if (char === '"') {
      if (inQuotes && next === '"') {
        current += '"'
        i += 1
      } else {
        inQuotes = !inQuotes
      }
    } else if (char === ',' && !inQuotes) {
      values.push(current)
      current = ''
    } else {
      current += char
    }
  }

  values.push(current)
  return values
}

const coercePrimitive = (value) => {
  const trimmed = value.trim()
  if (trimmed === '') return ''

  if (trimmed.toLowerCase() === 'true') return true
  if (trimmed.toLowerCase() === 'false') return false

  const num = Number(trimmed)
  if (!Number.isNaN(num) && trimmed !== '') return num

  return trimmed
}

const parseCsv = (content = '') => {
  const lines = content
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0)

  if (lines.length === 0) return []

  const headers = splitCsvLine(lines[0]).map((h) => h.trim())
  const rows = lines.slice(1).map((line) => {
    const values = splitCsvLine(line)
    const record = {}
    headers.forEach((header, idx) => {
      record[header] = coercePrimitive(values[idx] ?? '')
    })
    return record
  })

  return rows
}

const parseDatasetContent = (content = '', format = 'csv') => {
  if (!content) return []
  if (format === 'json') {
    try {
      return JSON.parse(content)
    } catch (err) {
      console.warn('Failed to parse JSON dataset, falling back to CSV.', err)
    }
  }
  return parseCsv(content)
}

const getDatasetKey = (entry, index = 0) => entry.baseName || entry.name || `Dataset ${index + 1}`

const groupResultsByDataset = (entries = []) => {
  const map = new Map()

  entries.forEach((entry, index) => {
    const key = getDatasetKey(entry, index)
    if (!map.has(key)) {
      map.set(key, [])
    }
    map.get(key).push(entry)
  })

  return Array.from(map.entries()).map(([name, runs]) => ({
    name,
    runs: [...runs].sort((a, b) => {
      const runA = typeof a.runNumber === 'number' ? a.runNumber : 0
      const runB = typeof b.runNumber === 'number' ? b.runNumber : 0
      return runA - runB
    }),
  }))
}

const describeValue = (value) => {
  const type = value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value
  if (typeof value === 'object' && value !== null) {
    return `${JSON.stringify(value)} (${type})`
  }
  return `${String(value)} (${type})`
}

const valuesEqual = (a, b) => {
  if (Number.isNaN(a) && Number.isNaN(b)) return true
  if (typeof a !== typeof b) return false
  if (typeof a === 'object') return JSON.stringify(a) === JSON.stringify(b)
  return a === b
}

const computeLineDiff = (groundTruth = '', constructed = '') => {
  const gtLines = groundTruth.split(/\r?\n/)
  const constructedLines = constructed.split(/\r?\n/)
  const maxLines = Math.max(gtLines.length, constructedLines.length)

  const lines = []
  for (let i = 0; i < maxLines; i += 1) {
    const gtLine = gtLines[i] ?? ''
    const consLine = constructedLines[i] ?? ''
    let status = 'unchanged'

    if (consLine !== gtLine) {
      if (consLine && !gtLine) {
        status = 'added'
      } else if (!consLine && gtLine) {
        status = 'removed'
      } else {
        status = 'changed'
      }
    }

    lines.push({ text: consLine || (status === 'removed' ? '[Removed]' : ''), status })
  }

  return lines
}

const computeDataDiff = (groundTruth = '', constructed = '', format = 'csv') => {
  const gtData = parseDatasetContent(groundTruth, format)
  const consData = parseDatasetContent(constructed, format)

  if (!Array.isArray(gtData) || !Array.isArray(consData)) {
    return computeLineDiff(groundTruth, constructed)
  }

  const lines = []
  const maxRows = Math.max(gtData.length, consData.length)

  for (let i = 0; i < maxRows; i += 1) {
    const gtRow = gtData[i]
    const consRow = consData[i]
    const rowLabel = `Row ${i + 1}`

    if (gtRow === undefined && consRow !== undefined) {
      lines.push({ text: `${rowLabel} added: ${describeValue(consRow)}`, status: 'added' })
      continue
    }
    if (gtRow !== undefined && consRow === undefined) {
      lines.push({ text: `${rowLabel} removed: ${describeValue(gtRow)}`, status: 'removed' })
      continue
    }

    const keys = new Set([...(gtRow ? Object.keys(gtRow) : []), ...(consRow ? Object.keys(consRow) : [])])
    keys.forEach((key) => {
      const gtValue = gtRow ? gtRow[key] : undefined
      const consValue = consRow ? consRow[key] : undefined

      if (gtValue === undefined && consValue !== undefined) {
        lines.push({
          text: `${rowLabel} field "${key}" added: ${describeValue(consValue)}`,
          status: 'added',
        })
      } else if (gtValue !== undefined && consValue === undefined) {
        lines.push({
          text: `${rowLabel} field "${key}" removed: ${describeValue(gtValue)}`,
          status: 'removed',
        })
      } else if (!valuesEqual(gtValue, consValue)) {
        lines.push({
          text: `${rowLabel} field "${key}" changed: expected ${describeValue(
            gtValue,
          )}, got ${describeValue(consValue)}`,
          status: 'changed',
        })
      }
    })
  }

  if (lines.length === 0) {
    return [{ text: 'No differences detected between datasets.', status: 'unchanged' }]
  }

  return lines
}

const formatMetric = (value, digits = 3) => {
  if (value === null || value === undefined) return '-'
  if (Number.isNaN(value)) return '-'
  return typeof value === 'number' ? value.toFixed(digits) : value
}

const formatMetricWithError = (mean, standardError, digits = 3) => {
  const meanText = formatMetric(mean, digits)
  if (standardError === null || standardError === undefined || Number.isNaN(standardError)) return meanText
  const errorText = typeof standardError === 'number' ? standardError.toFixed(digits) : standardError
  if (meanText === '-') return meanText
  return `${meanText} (SE=${errorText})`
}

const averageDatasetEvaluations = (entries = []) => {
  const createMetric = () => ({ sum: 0, count: 0 })
  const accum = {
    schema_metrics: {
      precision: createMetric(),
      recall: createMetric(),
      f1: createMetric(),
    },
    data_metrics: {
      overall_quality: createMetric(),
      category_accuracy: createMetric(),
      macro_f1: createMetric(),
      semantic_similarity: createMetric(),
      numeric_similarity: createMetric(),
    },
  }

  const missingMetrics = new Set()

  entries.forEach((entry) => {
    const evalData = entry.evaluation
    if (!evalData) return

    const missingDataMetrics = new Set(evalData.data_metrics?.missing_metrics || [])
    missingDataMetrics.forEach((metric) => missingMetrics.add(metric))

    const record = (group, key, value, treatMissingAsZero = false) => {
      if (typeof value === 'number' && !Number.isNaN(value)) {
        accum[group][key].sum += value
        accum[group][key].count += 1
      } else if (treatMissingAsZero) {
        accum[group][key].count += 1
      }
    }

    record('schema_metrics', 'precision', evalData.schema_metrics?.precision)
    record('schema_metrics', 'recall', evalData.schema_metrics?.recall)
    record('schema_metrics', 'f1', evalData.schema_metrics?.f1)
    record('data_metrics', 'overall_quality', evalData.data_metrics?.overall_quality)
    record('data_metrics', 'category_accuracy', evalData.data_metrics?.category_accuracy)
    record('data_metrics', 'macro_f1', evalData.data_metrics?.macro_f1)
    record(
      'data_metrics',
      'semantic_similarity',
      evalData.data_metrics?.semantic_similarity,
      missingDataMetrics.has('semantic_similarity'),
    )
    record(
      'data_metrics',
      'numeric_similarity',
      evalData.data_metrics?.numeric_similarity,
      missingDataMetrics.has('numeric_similarity'),
    )
  })

  const averageGroup = (group) =>
    Object.fromEntries(
      Object.entries(group).map(([key, value]) => [key, value.count > 0 ? value.sum / value.count : null]),
    )

  return {
    schema_metrics: averageGroup(accum.schema_metrics),
    data_metrics: { ...averageGroup(accum.data_metrics), missing_metrics: Array.from(missingMetrics) },
  }
}

const summarizeAggregatedEvaluations = (evaluations = []) => {
  const createMetric = () => ({ sum: 0, values: [], stderrSum: 0, stderrCount: 0 })
  const accum = {
    schema_metrics: {
      precision: createMetric(),
      recall: createMetric(),
      f1: createMetric(),
    },
    data_metrics: {
      overall_quality: createMetric(),
      category_accuracy: createMetric(),
      macro_f1: createMetric(),
      semantic_similarity: createMetric(),
      numeric_similarity: createMetric(),
    },
  }

  let evaluated = 0

  evaluations.forEach((evalData) => {
    if (!evalData) return

    let hasMetrics = false
    const record = (group, key, value) => {
      if (typeof value === 'number' && !Number.isNaN(value)) {
        accum[group][key].sum += value
        accum[group][key].values.push(value)
        hasMetrics = true
      }
    }

    const recordError = (group, key, value) => {
      if (typeof value === 'number' && !Number.isNaN(value)) {
        accum[group][key].stderrSum += value
        accum[group][key].stderrCount += 1
      }
    }

    record('schema_metrics', 'precision', evalData.schema_metrics?.precision)
    record('schema_metrics', 'recall', evalData.schema_metrics?.recall)
    record('schema_metrics', 'f1', evalData.schema_metrics?.f1)
    record('data_metrics', 'overall_quality', evalData.data_metrics?.overall_quality)
    record('data_metrics', 'category_accuracy', evalData.data_metrics?.category_accuracy)
    record('data_metrics', 'macro_f1', evalData.data_metrics?.macro_f1)
    record('data_metrics', 'semantic_similarity', evalData.data_metrics?.semantic_similarity)
    record('data_metrics', 'numeric_similarity', evalData.data_metrics?.numeric_similarity)

    recordError('schema_metrics', 'precision', evalData.schema_metrics_stderr?.precision)
    recordError('schema_metrics', 'recall', evalData.schema_metrics_stderr?.recall)
    recordError('schema_metrics', 'f1', evalData.schema_metrics_stderr?.f1)
    recordError('data_metrics', 'overall_quality', evalData.data_metrics_stderr?.overall_quality)
    recordError('data_metrics', 'category_accuracy', evalData.data_metrics_stderr?.category_accuracy)
    recordError('data_metrics', 'macro_f1', evalData.data_metrics_stderr?.macro_f1)
    recordError('data_metrics', 'semantic_similarity', evalData.data_metrics_stderr?.semantic_similarity)
    recordError('data_metrics', 'numeric_similarity', evalData.data_metrics_stderr?.numeric_similarity)

    if (hasMetrics) evaluated += 1
  })

  const averageGroup = (group) =>
    Object.fromEntries(
      Object.entries(group).map(([key, value]) => [key, value.values.length > 0 ? value.sum / value.values.length : null]),
    )

  const standardErrorGroup = (group) =>
    Object.fromEntries(
      Object.entries(group).map(([key, value]) => {
        if (value.stderrCount > 0) {
          return [key, value.stderrSum / value.stderrCount]
        }

        if (!value.values.length) return [key, null]
        const mean = value.sum / value.values.length
        const variance = value.values.reduce((sum, current) => sum + (current - mean) ** 2, 0) / value.values.length
        const standardDeviation = Math.sqrt(variance)
        return [key, standardDeviation / Math.sqrt(value.values.length)]
      }),
    )

  return {
    evaluated,
    schema_metrics: averageGroup(accum.schema_metrics),
    schema_metrics_stderr: standardErrorGroup(accum.schema_metrics),
    data_metrics: averageGroup(accum.data_metrics),
    data_metrics_stderr: standardErrorGroup(accum.data_metrics),
  }
}

const computeAggregatedEvaluation = (entries = []) => {
  const datasetBuckets = new Map()

  entries.forEach((entry, index) => {
    const key = getDatasetKey(entry, index)
    if (!datasetBuckets.has(key)) {
      datasetBuckets.set(key, [])
    }
    datasetBuckets.get(key).push(entry)
  })

  const datasetEntries = Array.from(datasetBuckets.values()).map((runs) => ({
    evaluation: averageDatasetEvaluations(runs),
  }))

  const createMetric = () => ({ sum: 0, values: [] })
  const accum = {
    schema_metrics: {
      precision: createMetric(),
      recall: createMetric(),
      f1: createMetric(),
    },
    data_metrics: {
      overall_quality: createMetric(),
      category_accuracy: createMetric(),
      macro_f1: createMetric(),
      semantic_similarity: createMetric(),
      numeric_similarity: createMetric(),
    },
  }

  let datasetsEvaluated = 0

  datasetEntries.forEach((entry) => {
    const evalData = entry.evaluation
    if (!evalData) return

    let hasMetrics = false
    const record = (group, key, value, treatMissingAsZero = false) => {
      if (typeof value === 'number' && !Number.isNaN(value)) {
        accum[group][key].sum += value
        accum[group][key].values.push(value)
        hasMetrics = true
      } else if (treatMissingAsZero) {
        accum[group][key].values.push(0)
        hasMetrics = true
      }
    }

    const missingDataMetrics = new Set(evalData.data_metrics?.missing_metrics || [])

    record('schema_metrics', 'precision', evalData.schema_metrics?.precision)
    record('schema_metrics', 'recall', evalData.schema_metrics?.recall)
    record('schema_metrics', 'f1', evalData.schema_metrics?.f1)
    record('data_metrics', 'overall_quality', evalData.data_metrics?.overall_quality)
    record('data_metrics', 'category_accuracy', evalData.data_metrics?.category_accuracy)
    record('data_metrics', 'macro_f1', evalData.data_metrics?.macro_f1)
    record(
      'data_metrics',
      'semantic_similarity',
      evalData.data_metrics?.semantic_similarity,
      missingDataMetrics.has('semantic_similarity'),
    )
    record(
      'data_metrics',
      'numeric_similarity',
      evalData.data_metrics?.numeric_similarity,
      missingDataMetrics.has('numeric_similarity'),
    )

    if (hasMetrics) datasetsEvaluated += 1
  })

  const averageGroup = (group) =>
    Object.fromEntries(
      Object.entries(group).map(([key, value]) => [key, value.values.length > 0 ? value.sum / value.values.length : null]),
    )

  const standardErrorGroup = (group) =>
    Object.fromEntries(
      Object.entries(group).map(([key, value]) => {
        if (!value.values.length) return [key, null]
        const mean = value.sum / value.values.length
        const variance =
          value.values.reduce((sum, current) => sum + (current - mean) ** 2, 0) / value.values.length
        const standardDeviation = Math.sqrt(variance)
        return [key, standardDeviation / Math.sqrt(value.values.length)]
      }),
    )

  return {
    datasetsEvaluated,
    schema_metrics: averageGroup(accum.schema_metrics),
    schema_metrics_stderr: standardErrorGroup(accum.schema_metrics),
    data_metrics: averageGroup(accum.data_metrics),
    data_metrics_stderr: standardErrorGroup(accum.data_metrics),
  }
}

const computeRunAggregatedEvaluation = (entries = []) => {
  const runBuckets = new Map()

  entries.forEach((entry) => {
    const runKey = typeof entry.runNumber === 'number' ? entry.runNumber : 1
    if (!runBuckets.has(runKey)) {
      runBuckets.set(runKey, [])
    }
    runBuckets.get(runKey).push(entry)
  })

  const runEvaluations = Array.from(runBuckets.values()).map((runEntries) =>
    computeAggregatedEvaluation(runEntries),
  )

  const aggregated = summarizeAggregatedEvaluations(runEvaluations)
  return {
    ...aggregated,
    runsEvaluated: aggregated.evaluated,
    datasetsEvaluated: runEvaluations.length,
  }
}

const crcTable = (() => {
  const table = new Uint32Array(256)
  for (let i = 0; i < 256; i += 1) {
    let c = i
    for (let k = 0; k < 8; k += 1) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
    }
    table[i] = c >>> 0
  }
  return table
})()

const crc32 = (bytes) => {
  let crc = 0xffffffff
  for (let i = 0; i < bytes.length; i += 1) {
    crc = (crc >>> 8) ^ crcTable[(crc ^ bytes[i]) & 0xff]
  }
  return (crc ^ -1) >>> 0
}

const base64ToBytes = (base64) => {
  const binary = atob(base64)
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i)
  }
  return bytes
}

const buildZipBlob = (entries) => {
  const encoder = new TextEncoder()
  const fileChunks = []
  const centralRecords = []
  let offset = 0

  entries.forEach((entry, index) => {
    const name = entry.name || `file-${index + 1}`
    const nameBytes = encoder.encode(name)
    const dataBytes = entry.content instanceof Uint8Array
      ? entry.content
      : encoder.encode(entry.content || '')
    const crc = crc32(dataBytes)

    const localHeader = new Uint8Array(30 + nameBytes.length)
    const localView = new DataView(localHeader.buffer)
    localView.setUint32(0, 0x04034b50, true)
    localView.setUint16(4, 20, true)
    localView.setUint16(6, 0, true)
    localView.setUint16(8, 0, true)
    localView.setUint16(10, 0, true)
    localView.setUint16(12, 0, true)
    localView.setUint32(14, crc, true)
    localView.setUint32(18, dataBytes.length, true)
    localView.setUint32(22, dataBytes.length, true)
    localView.setUint16(26, nameBytes.length, true)
    localView.setUint16(28, 0, true)
    localHeader.set(nameBytes, 30)
    fileChunks.push(localHeader, dataBytes)

    const centralHeader = new Uint8Array(46 + nameBytes.length)
    const centralView = new DataView(centralHeader.buffer)
    centralView.setUint32(0, 0x02014b50, true)
    centralView.setUint16(4, 20, true)
    centralView.setUint16(6, 20, true)
    centralView.setUint16(8, 0, true)
    centralView.setUint16(10, 0, true)
    centralView.setUint16(12, 0, true)
    centralView.setUint16(14, 0, true)
    centralView.setUint32(16, crc, true)
    centralView.setUint32(20, dataBytes.length, true)
    centralView.setUint32(24, dataBytes.length, true)
    centralView.setUint16(28, nameBytes.length, true)
    centralView.setUint16(30, 0, true)
    centralView.setUint16(32, 0, true)
    centralView.setUint16(34, 0, true)
    centralView.setUint16(36, 0, true)
    centralView.setUint32(38, 0, true)
    centralView.setUint32(42, offset, true)
    centralHeader.set(nameBytes, 46)
    centralRecords.push(centralHeader)

    offset += localHeader.length + dataBytes.length
  })

  const centralSize = centralRecords.reduce((sum, record) => sum + record.length, 0)
  const centralOffset = offset
  const endRecord = new Uint8Array(22)
  const endView = new DataView(endRecord.buffer)
  endView.setUint32(0, 0x06054b50, true)
  endView.setUint16(4, 0, true)
  endView.setUint16(6, 0, true)
  endView.setUint16(8, entries.length, true)
  endView.setUint16(10, entries.length, true)
  endView.setUint32(12, centralSize, true)
  endView.setUint32(16, centralOffset, true)
  endView.setUint16(20, 0, true)

  return new Blob([...fileChunks, ...centralRecords, endRecord], { type: 'application/zip' })
}

function App() {
  const [source, setSource] = useState(createEmptySelection)
  const [target, setTarget] = useState(createEmptySelection)
  const [evaluationRequested, setEvaluationRequested] = useState(false)
  const [results, setResults] = useState([])
  const [currentDatasetIndex, setCurrentDatasetIndex] = useState(0)
  const [currentRunIndex, setCurrentRunIndex] = useState(0)
  const [steps, setSteps] = useState([])
  const [download, setDownload] = useState({ url: null, filename: 'results.zip' })
  const [resultPreview, setResultPreview] = useState('')
  const [fieldMappings, setFieldMappings] = useState([])
  const [integrationDecision, setIntegrationDecision] = useState(null)
  const [integrationReason, setIntegrationReason] = useState('')
  const [evaluation, setEvaluation] = useState(null)
  const [approach, setApproach] = useState('baseline_llm')
  const [runCount, setRunCount] = useState(1)
  const [runLog, setRunLog] = useState([])
  const [availableContext, setAvailableContext] = useState({ description: false, semantic: false })
  const [selectedContext, setSelectedContext] = useState('none')
  const [pendingPairs, setPendingPairs] = useState([])
  const [showContextModal, setShowContextModal] = useState(false)
  const [isProcessing, setIsProcessing] = useState(false)
  const [runProgress, setRunProgress] = useState(0)
  const [groundTruthPreviews, setGroundTruthPreviews] = useState({})
  const [aggregatedCharts, setAggregatedCharts] = useState({
    schemaChart: null,
    dataChart: null,
    loading: false,
    error: null,
  })
  const detectedGroundTruths = source.groundTruths || []
  const isSourceFolder = source.mode === 'folder'
  const evaluationEnabled = isSourceFolder && detectedGroundTruths.length > 0
  const [arrows, setArrows] = useState({
    source: '',
    target: '',
    groundTruth: '',
    down: { x1: 0, y1: 0, x2: 0, y2: 0 },
  })

  const clearDownload = () => {
    setDownload((prev) => {
      if (prev.url) URL.revokeObjectURL(prev.url)
      return { url: null, filename: 'results.zip' }
    })
  }

  const resetOutputs = () => {
    clearDownload()
    setResults([])
    setSteps([])
    setFieldMappings([])
    setIntegrationDecision(null)
    setIntegrationReason('')
    setResultPreview('')
    setEvaluation(null)
    setRunProgress(0)
    setCurrentDatasetIndex(0)
    setCurrentRunIndex(0)
  }

  const appendLogs = (entries) => {
    if (!entries || entries.length === 0) return
    setRunLog((prev) => [...prev, ...entries])
  }

  const buildPairs = () => {
    const logs = []
    const sourceMap = new Map(source.datasets.map((item) => [item.name, item]))
    const primaryTarget = target.datasets[0] || null
    const gtMap = new Map((source.groundTruths || []).map((entry) => [entry.name, entry.file]))
    const pairs = []

    if (!primaryTarget) {
      logs.push('Target dataset is missing. Please upload exactly one target dataset.')
      return { pairs, logs }
    }

    if (target.datasets.length > 1) {
      logs.push('Multiple target datasets detected. Using the first one for all source mappings.')
    }

    sourceMap.forEach((srcItem, name) => {
      const groundTruthFile = srcItem.groundTruth || gtMap.get(name) || null
      pairs.push({ name, source: srcItem, target: primaryTarget, groundTruth: groundTruthFile })
    })

    pairs.sort((a, b) => a.name.localeCompare(b.name))
    return { pairs, logs }
  }

  const prepareContextOptions = (pairs) => {
    const options = {
      description: pairs.some(
        (pair) => pair.source.description && pair.target.description,
      ),
      semantic: pairs.some((pair) => pair.source.semantic && pair.target.semantic),
    }
    return options
  }

  const updateArrows = () => {
    const container = document.querySelector('.app-container')
    const sourceBox = document.getElementById('source-box')
    const targetBox = document.getElementById('target-box')
    const groundTruthBox = document.getElementById('ground-truth-box')
    const pipelineBox = document.getElementById('pipeline-box')
    const downloadBox = document.getElementById('download-box')
    if (
      !container ||
      !sourceBox ||
      !targetBox ||
      !groundTruthBox ||
      !pipelineBox ||
      !downloadBox
    )
      return

    const containerRect = container.getBoundingClientRect()
    const sourceRect = sourceBox.getBoundingClientRect()
    const targetRect = targetBox.getBoundingClientRect()
    const groundTruthRect = groundTruthBox.getBoundingClientRect()
    const pipelineRect = pipelineBox.getBoundingClientRect()
    const downloadRect = downloadBox.getBoundingClientRect()

    const pipelineCenterX = pipelineRect.left + pipelineRect.width / 2 - containerRect.left
    const pipelineTop = pipelineRect.top - containerRect.top
    const pipelineBottom = pipelineRect.bottom - containerRect.top

    const sourceStartX = sourceRect.right - containerRect.left
    const sourceStartY = sourceRect.top + sourceRect.height / 2 - containerRect.top
    const sourcePoints = `${sourceStartX},${sourceStartY} ${pipelineCenterX},${sourceStartY} ${pipelineCenterX},${pipelineTop}`

    const targetStartX = targetRect.left - containerRect.left
    const targetStartY = targetRect.top + targetRect.height / 2 - containerRect.top
    const targetPoints = `${targetStartX},${targetStartY} ${pipelineCenterX},${targetStartY} ${pipelineCenterX},${pipelineTop}`

    const groundTruthStartX = groundTruthRect.right - containerRect.left
    const groundTruthStartY =
      groundTruthRect.top + groundTruthRect.height / 2 - containerRect.top
    const resultEntryX = downloadRect.left - containerRect.left
    const groundTruthPoints = `${groundTruthStartX},${groundTruthStartY} ${resultEntryX},${groundTruthStartY}`

    const resultLeft = downloadRect.left - containerRect.left
    const resultRight = downloadRect.right - containerRect.left
    const resultTop = downloadRect.top - containerRect.top
    const downwardArrowX = Math.min(Math.max(pipelineCenterX, resultLeft), resultRight)

    setArrows({
      source: sourcePoints,
      target: targetPoints,
      groundTruth: groundTruthPoints,
      down: {
        x1: downwardArrowX,
        y1: pipelineBottom,
        x2: downwardArrowX,
        y2: resultTop,
      },
    })
  }

  const renderStepDetails = (details) => {
    if (!details) {
      return <p className="mb-0 text-muted">No details provided.</p>
    }
    if (Array.isArray(details)) {
      return details.map((line, idx) => (
        <p key={idx} className="mb-2">
          {line}
        </p>
      ))
    }
    if (typeof details === 'object') {
      return <pre className="step-json">{JSON.stringify(details, null, 2)}</pre>
    }
    return details
      .toString()
      .split('\n')
      .map((line, idx) => (
        <p key={idx} className="mb-2">
          {line}
        </p>
      ))
  }

  const updateActiveResult = (active) => {
    if (!active) return
    setSteps(active.steps || [])
    setFieldMappings(Array.isArray(active.fieldMappings) ? active.fieldMappings : [])
    setIntegrationDecision(active.integrationDecision || null)
    setIntegrationReason(active.integrationReason || '')
    setResultPreview(active.preview || '')
    setEvaluation(active.evaluation || null)
  }

  const findResultPosition = (entries, targetEntry) => {
    const groups = groupResultsByDataset(entries)
    const fallbackIndex = Math.max(0, entries.indexOf(targetEntry))
    const datasetKey = getDatasetKey(targetEntry, fallbackIndex)
    const datasetIdx = Math.max(0, groups.findIndex((group) => group.name === datasetKey))
    const runs = groups[datasetIdx]?.runs || []
    const runIdx = runs.findIndex(
      (run) =>
        run === targetEntry ||
        (run.name === targetEntry.name &&
          run.runNumber === targetEntry.runNumber &&
          run.baseName === targetEntry.baseName),
    )

    return {
      datasetIdx,
      runIdx: runIdx >= 0 ? runIdx : 0,
    }
  }

  const prepareZip = (entries) => {
    if (!entries.length) {
      clearDownload()
      return
    }

    const files = entries.flatMap((entry, idx) => {
      const safeName = entry.name || `dataset-${idx + 1}`
      const basePath = `results/${safeName}`
      const hasData = entry.integratedData !== null && entry.integratedData !== undefined

      const artifacts = []

      if (hasData) {
        artifacts.push({
          name: `${basePath}/integrated.${entry.outputExtension || 'csv'}`,
          content: entry.integratedData || '',
        })
      } else {
        artifacts.push({
          name: `${basePath}/error.txt`,
          content: entry.integrationReason || 'No output generated.',
        })
      }

      artifacts.push({
        name: `${basePath}/steps.json`,
        content: JSON.stringify(entry.steps || [], null, 2),
      })

      artifacts.push({
        name: `${basePath}/field_mappings.json`,
        content: JSON.stringify(entry.fieldMappings || [], null, 2),
      })

      artifacts.push({
        name: `${basePath}/evaluation.json`,
        content: JSON.stringify(entry.evaluation || {}, null, 2),
      })

      return artifacts
    })

    if (runLog.length > 0) {
      files.push({ name: 'logs/pipeline.log', content: runLog.join('\n') })
    }

    files.push({
      name: 'aggregated_evaluation/summary.json',
      content: JSON.stringify(aggregatedEvaluation, null, 2),
    })

    if (aggregatedRunEvaluations.length > 0) {
      files.push({
        name: 'aggregated_evaluation/run_summaries.json',
        content: JSON.stringify(aggregatedRunEvaluations, null, 2),
      })
    }

    if (aggregatedCharts.schemaChart) {
      files.push({
        name: 'aggregated_evaluation/schema_chart.png',
        content: base64ToBytes(aggregatedCharts.schemaChart),
      })
    }

    if (aggregatedCharts.dataChart) {
      files.push({
        name: 'aggregated_evaluation/data_chart.png',
        content: base64ToBytes(aggregatedCharts.dataChart),
      })
    }

    const blob = buildZipBlob(files)
    setDownload((prev) => {
      if (prev.url) URL.revokeObjectURL(prev.url)
      return { url: URL.createObjectURL(blob), filename: 'results.zip' }
    })
  }

  const processPairs = async () => {
    setShowContextModal(false)
    if (pendingPairs.length === 0) return
    const runs = Math.max(1, Math.floor(Number(runCount) || 1))
    if (runs !== runCount) {
      setRunCount(runs)
    }
    resetOutputs()
    setIsProcessing(true)
    setRunProgress(0)
    appendLogs([`Starting processing for ${pendingPairs.length} dataset pair(s) across ${runs} run(s).`])
    const collectedResults = []
    const logMessages = []
    const totalIterations = pendingPairs.length * runs

    for (let runIndex = 0; runIndex < runs; runIndex += 1) {
      logMessages.push(`Run ${runIndex + 1} of ${runs} started.`)
      for (const [index, pair] of pendingPairs.entries()) {
        setSteps([{ step: 'Preparing', details: `Processing ${pair.name} (run ${runIndex + 1})...` }])
        const form = new FormData()
        form.append('source_dataset', pair.source.dataset)
        form.append('target_dataset', pair.target.dataset)
        const useDescriptions =
          selectedContext === 'description' && pair.source.description && pair.target.description
        const useSemantics =
          selectedContext === 'semantic' && pair.source.semantic && pair.target.semantic

        if (selectedContext === 'description' && !useDescriptions) {
          logMessages.push(
            `Descriptions for ${pair.name} are incomplete. Running without additional context.`,
          )
        }
        if (selectedContext === 'semantic' && !useSemantics) {
          logMessages.push(
            `Semantic models for ${pair.name} are incomplete. Running without additional context.`,
          )
        }

        if (useDescriptions) {
          form.append('source_description', pair.source.description)
          form.append('target_description', pair.target.description)
        }
        if (useSemantics) {
          form.append('source_semantic', pair.source.semantic)
          form.append('target_semantic', pair.target.semantic)
        }
        const shouldEvaluate = evaluationRequested && evaluationEnabled
        const pairGroundTruth = pair.groundTruth
        if (shouldEvaluate && pairGroundTruth) {
          form.append('ground_truth', pairGroundTruth)
          form.append('evaluate', 'true')
        } else {
          form.append('evaluate', 'false')
          if (shouldEvaluate && !pairGroundTruth) {
            logMessages.push(
              `Evaluation skipped for ${pair.name} because no matching Ground Truth file was detected.`,
            )
          }
        }
        form.append('approach', approach)

        try {
          const res = await fetch('http://localhost:8000/align', {
            method: 'POST',
            body: form,
          })
          let data = null
          try {
            data = await res.json()
          } catch (parseErr) {
            // ignore parsing errors to surface status codes
          }
          if (!res.ok) {
            const detail = data && typeof data === 'object' ? data.detail : null
            const message = detail || `Pipeline failed with status ${res.status}`
            throw new Error(message)
          }
          const payload = data || {}
          const integratedString = normalizeIntegratedData(payload.integrated_data)
          const outputExtension = datasetExtension(pair.target.dataset?.name)
          const displayName = runs > 1 ? `${pair.name} (run ${runIndex + 1})` : pair.name
          const resultEntry = {
            name: displayName,
            baseName: pair.name,
            runNumber: runIndex + 1,
            steps: payload.steps || [],
            fieldMappings: Array.isArray(payload.field_mappings) ? payload.field_mappings : [],
            integrationDecision: payload.integration_decision || null,
            integrationReason: payload.integration_reason || '',
            preview: integratedString,
            integratedData: integratedString,
            outputExtension,
            evaluation: payload.evaluation || null,
          }
          collectedResults.push(resultEntry)
          setResults([...collectedResults])
          const position = findResultPosition(collectedResults, resultEntry)
          setCurrentDatasetIndex(position.datasetIdx)
          setCurrentRunIndex(position.runIdx)
          updateActiveResult(resultEntry)
        } catch (err) {
          const displayName = runs > 1 ? `${pair.name} (run ${runIndex + 1})` : pair.name
          const failure = {
            name: displayName,
            baseName: pair.name,
            runNumber: runIndex + 1,
            steps: [{ step: 'Error', details: err.message }],
            fieldMappings: [],
            integrationDecision: 'not_integrate',
            integrationReason: err.message,
            preview: '',
            integratedData: null,
            outputExtension: 'txt',
            evaluation: null,
          }
          collectedResults.push(failure)
          setResults([...collectedResults])
          const position = findResultPosition(collectedResults, failure)
          setCurrentDatasetIndex(position.datasetIdx)
          setCurrentRunIndex(position.runIdx)
          updateActiveResult(failure)
          logMessages.push(`Error while processing ${pair.name} (run ${runIndex + 1}): ${err.message}`)
        }

        const completedIterations = runIndex * pendingPairs.length + index + 1
        const progressValue = Math.round((completedIterations / totalIterations) * 100)
        setRunProgress(progressValue)
      }
      logMessages.push(`Run ${runIndex + 1} of ${runs} finished.`)
    }

    appendLogs(logMessages)
    prepareZip(collectedResults)
    setIsProcessing(false)
    setRunProgress(100)
  }

  const handleStartClick = () => {
    const { pairs, logs } = buildPairs()
    setRunLog(logs)
    if (pairs.length === 0) {
      setSteps([{ step: 'Error', details: 'No matching dataset pairs found.' }])
      setIntegrationDecision('not_integrate')
      setIntegrationReason('Please provide source and target files that share matching names.')
      setResultPreview('')
      setFieldMappings([])
      clearDownload()
      return
    }
    const contextOptions = prepareContextOptions(pairs)
    setAvailableContext(contextOptions)
    setSelectedContext('none')
    setPendingPairs(pairs)
    setShowContextModal(true)
  }

  useEffect(() => {
    document.title = 'Schema Alignment Tool'
  }, [])

  useEffect(() => {
    if (!evaluationEnabled && evaluationRequested) {
      setEvaluationRequested(false)
    }
  }, [evaluationEnabled, evaluationRequested])

  useEffect(() => {
    updateArrows()
  }, [
    steps,
    fieldMappings,
    integrationDecision,
    download.url,
    source.datasets,
    target.datasets,
    resultPreview,
    results.length,
  ])

  useEffect(() => {
    window.addEventListener('resize', updateArrows)
    return () => window.removeEventListener('resize', updateArrows)
  }, [])

  useEffect(() => {
    let canceled = false
    const loadPreviews = async () => {
      const entries = source.groundTruths || []
      if (!entries.length) {
        setGroundTruthPreviews({})
        return
      }
      const previewPairs = await Promise.all(
        entries.map(async (entry) => {
          try {
            const content = await readFileAsText(entry.file)
            return [entry.name, content]
          } catch (err) {
            console.error('Failed to read ground truth file', err)
            return [entry.name, '']
          }
        }),
      )
      if (!canceled) {
        setGroundTruthPreviews(Object.fromEntries(previewPairs))
      }
    }

    loadPreviews()

    return () => {
      canceled = true
    }
  }, [source.groundTruths])

  useEffect(() => {
    return () => {
      if (download.url) {
        URL.revokeObjectURL(download.url)
      }
    }
  }, [download.url])

  const aggregatedEvaluation = useMemo(() => computeRunAggregatedEvaluation(results), [results])

  const aggregatedRunEvaluations = useMemo(() => {
    const runBuckets = new Map()

    results.forEach((entry) => {
      const runKey = typeof entry.runNumber === 'number' ? entry.runNumber : 1
      if (!runBuckets.has(runKey)) {
        runBuckets.set(runKey, [])
      }
      runBuckets.get(runKey).push(entry)
    })

    return Array.from(runBuckets.entries())
      .sort(([a], [b]) => a - b)
      .map(([runNumber, runEntries]) => ({
        runNumber,
        evaluation: computeAggregatedEvaluation(runEntries),
      }))
  }, [results])

  const datasetGroups = useMemo(() => groupResultsByDataset(results), [results])

  useEffect(() => {
    if (datasetGroups.length === 0) {
      setCurrentDatasetIndex(0)
      setCurrentRunIndex(0)
      return
    }

    const clampedDatasetIdx = Math.min(currentDatasetIndex, datasetGroups.length - 1)
    const runs = datasetGroups[clampedDatasetIdx]?.runs || []
    const clampedRunIdx = Math.min(currentRunIndex, Math.max(0, runs.length - 1))

    if (clampedDatasetIdx !== currentDatasetIndex) {
      setCurrentDatasetIndex(clampedDatasetIdx)
      setCurrentRunIndex(0)
      return
    }

    if (clampedRunIdx !== currentRunIndex) {
      setCurrentRunIndex(clampedRunIdx)
    }
  }, [datasetGroups, currentDatasetIndex, currentRunIndex])

  const activeDatasetGroup = datasetGroups[currentDatasetIndex] || null
  const activeResult = activeDatasetGroup?.runs[currentRunIndex] || null

  useEffect(() => {
    if (!activeResult) return
    updateActiveResult(activeResult)
  }, [activeResult])

  useEffect(() => {
    let canceled = false

    if (aggregatedEvaluation.datasetsEvaluated > 0) {
      setAggregatedCharts((prev) => ({ ...prev, loading: true, error: null }))
      fetch('http://localhost:8000/aggregated-evaluation/charts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ aggregated: aggregatedEvaluation }),
      })
        .then((res) => {
          if (!res.ok) {
            throw new Error(`Backend returned status ${res.status}`)
          }
          return res.json()
        })
        .then((data) => {
          if (canceled) return
          setAggregatedCharts({
            schemaChart: data.schema_chart || null,
            dataChart: data.data_chart || null,
            loading: false,
            error: null,
          })
        })
        .catch((err) => {
          if (canceled) return
          setAggregatedCharts({ schemaChart: null, dataChart: null, loading: false, error: err.message })
        })
    } else {
      setAggregatedCharts({ schemaChart: null, dataChart: null, loading: false, error: null })
    }

    return () => {
      canceled = true
    }
  }, [aggregatedEvaluation])

  useEffect(() => {
    if (results.length === 0) {
      clearDownload()
      return
    }
    prepareZip(results)
  }, [results, aggregatedEvaluation, aggregatedCharts.schemaChart, aggregatedCharts.dataChart, runLog])

  const activeGroundTruthEntry = useMemo(() => {
    if (!activeResult) return null
    const groundTruthEntries = source.groundTruths || []
    const baseName = activeResult.baseName || activeResult.name
    return groundTruthEntries.find((entry) => entry.name === baseName) || null
  }, [activeResult, source.groundTruths])

  const activeGroundTruthPreview = activeGroundTruthEntry
    ? groundTruthPreviews[activeGroundTruthEntry.name] || ''
    : ''

  const datasetFormat = useMemo(
    () =>
      datasetExtension(
        activeGroundTruthEntry?.file?.name || activeResult?.outputExtension || activeResult?.baseName || activeResult?.name,
      ),
    [activeGroundTruthEntry?.file?.name, activeResult?.outputExtension, activeResult?.baseName, activeResult?.name],
  )

  const renderAggregatedMetrics = (evaluationData) => (
    <>
      <div className="metric-group">
        <h6 className="mb-2">Schema-level metrics (Ø)</h6>
        <ul className="mb-2 small">
          <li>
            Precision:{' '}
            {formatMetricWithError(
              evaluationData.schema_metrics?.precision,
              evaluationData.schema_metrics_stderr?.precision,
            )}
          </li>
          <li>
            Recall:{' '}
            {formatMetricWithError(
              evaluationData.schema_metrics?.recall,
              evaluationData.schema_metrics_stderr?.recall,
            )}
          </li>
          <li>
            F1:{' '}
            {formatMetricWithError(
              evaluationData.schema_metrics?.f1,
              evaluationData.schema_metrics_stderr?.f1,
            )}
          </li>
        </ul>
      </div>
      <div className="metric-group">
        <h6 className="mb-2">Data-level metrics (Ø)</h6>
        <ul className="mb-0 small">
          <li>
            Data-level score:{' '}
            {formatMetricWithError(
              evaluationData.data_metrics?.overall_quality,
              evaluationData.data_metrics_stderr?.overall_quality,
            )}
          </li>
          <li>
            Category accuracy:{' '}
            {formatMetricWithError(
              evaluationData.data_metrics?.category_accuracy,
              evaluationData.data_metrics_stderr?.category_accuracy,
            )}
          </li>
          <li>
            Macro-F1:{' '}
            {formatMetricWithError(
              evaluationData.data_metrics?.macro_f1,
              evaluationData.data_metrics_stderr?.macro_f1,
            )}
          </li>
          <li>
            Semantic similarity:{' '}
            {formatMetricWithError(
              evaluationData.data_metrics?.semantic_similarity,
              evaluationData.data_metrics_stderr?.semantic_similarity,
            )}
          </li>
          <li>
            Numeric similarity:{' '}
            {formatMetricWithError(
              evaluationData.data_metrics?.numeric_similarity,
              evaluationData.data_metrics_stderr?.numeric_similarity,
            )}
          </li>
        </ul>
      </div>
    </>
  )

  return (
    <div className="app-container">
      <div className="node-row top-row">
        <UploadBox title="Source" onChange={setSource} containerId="source-box" />
        <UploadBox
          title="Target"
          onChange={setTarget}
          containerId="target-box"
          allowGroundTruth={false}
          maxDatasets={1}
        />
      </div>

      <div className="pipeline-wrapper">
        <div id="pipeline-box" className="box">
          <h3 className="text-center">Pipeline</h3>
          <div className="mb-3 approach-select text-start">
            <label className="form-label" htmlFor="approach-select">
              Select approach
            </label>
            <select
              id="approach-select"
              className="form-select"
              value={approach}
              onChange={(event) => setApproach(event.target.value)}
            >
              <option value="baseline_classical">Classical Baseline</option>
              <option value="baseline_llm">Naïve LLM</option>
              <option value="single_user_agent">Agentic LLM</option>
            </select>
            {approach === 'baseline_classical' && (
              <p className="mt-2 mb-0 small text-muted">
                Additional descriptions or semantic models are not used by the classical baseline.
              </p>
            )}
          </div>
          <div className="mb-3 text-start">
            <label className="form-label" htmlFor="run-count-input">
              Number of runs
            </label>
            <input
              id="run-count-input"
              type="number"
              min="1"
              value={runCount}
              onChange={(event) => setRunCount(Math.max(1, Math.floor(Number(event.target.value) || 1)))}
              className="form-control"
            />
            <p className="text-muted small mb-0">Specify how many times the pipeline should repeat.</p>
          </div>
          <button className="btn btn-tron mt-2" onClick={handleStartClick} disabled={isProcessing}>
            <i className={`fa-solid ${isProcessing ? 'fa-spinner fa-spin' : 'fa-play'} me-2`} />
            {isProcessing ? `Running (${runProgress}%)` : 'Start'}
          </button>
          {isProcessing && (
            <div className="progress-status mt-2 text-start">
              <div className="progress-bar-outer">
                <div className="progress-bar-inner" style={{ width: `${runProgress}%` }} />
              </div>
              <p className="small text-muted mb-0">Processing datasets... hang tight.</p>
            </div>
          )}
          {steps.length > 0 && (
            <div id="steps-container" className="text-start mt-3">
              {steps.map((s, i) => (
                <details key={i} className="step-item" open={i === 0}>
                  <summary>
                    <strong>{s.step}</strong>
                  </summary>
                  <div className="step-content">{renderStepDetails(s.details)}</div>
                </details>
              ))}
            </div>
          )}
          {integrationDecision && (
            <div className="decision-banner">
              <div>
                <strong>Decision:</strong>{' '}
                {integrationDecision === 'integrate' ? 'Integration proposed' : 'Integration skipped'}
              </div>
              {integrationReason && <div className="mt-1">{integrationReason}</div>}
            </div>
          )}
          {fieldMappings.length > 0 && (
            <div className="mapping-table">
              <h5>Field Mappings</h5>
              <table>
                <thead>
                  <tr>
                    <th>Source</th>
                    <th>Target</th>
                    <th>Confidence</th>
                    <th>Notes</th>
                  </tr>
                </thead>
                <tbody>
                  {fieldMappings.map((mapping, idx) => {
                    const confidence =
                      typeof mapping.confidence === 'number'
                        ? mapping.confidence
                        : typeof mapping.validation_score === 'number'
                          ? mapping.validation_score
                          : null
                    const notes = (() => {
                      if (mapping.notes) return mapping.notes
                      if (mapping.validation_details && typeof mapping.validation_details === 'object') {
                        return Object.entries(mapping.validation_details)
                          .map(([key, value]) => {
                            if (value && typeof value === 'object' && 'score' in value) {
                              return `${key}: ${value.score}`
                            }
                            return `${key}: ${value}`
                          })
                          .join(', ')
                      }
                      return ''
                    })()
                    return (
                      <tr key={`${mapping.source}-${mapping.target}-${idx}`}>
                        <td>{mapping.source || mapping.original_name || '-'}</td>
                        <td>{mapping.target || mapping.target_field || '-'}</td>
                        <td>{confidence !== null ? confidence.toFixed(2) : '-'}</td>
                        <td>{notes || '-'}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      <div className="node-row bottom-row">
        <GroundTruthBox
          detectedGroundTruths={detectedGroundTruths}
          isFolderUpload={isSourceFolder}
          containerId="ground-truth-box"
        />
        <div id="download-box" className="box text-center result-box">
          <div className="results-header mb-3">
            <h3 className="results-title text-center mb-0">Results &amp; Evaluation</h3>
            <div className="paging-stack">
              <div className="paging-controls">
                <span className="text-muted small">Runs</span>
                <div className="pager-buttons">
                  <button
                    className="btn btn-sm btn-outline-info"
                    disabled={currentRunIndex === 0 || !activeDatasetGroup || activeDatasetGroup.runs.length === 0}
                    onClick={() => setCurrentRunIndex((prev) => Math.max(0, prev - 1))}
                    aria-label="Previous run"
                  >
                    <i className="fa-solid fa-chevron-left" />
                  </button>
                  <button
                    className="btn btn-sm btn-outline-info"
                    disabled={!activeDatasetGroup || currentRunIndex >= (activeDatasetGroup?.runs.length || 0) - 1}
                    onClick={() =>
                      setCurrentRunIndex((prev) =>
                        Math.min((activeDatasetGroup?.runs.length || 1) - 1, prev + 1),
                      )
                    }
                    aria-label="Next run"
                  >
                    <i className="fa-solid fa-chevron-right" />
                  </button>
                </div>
                <span className="text-muted small">
                  {activeDatasetGroup
                    ? `Run ${currentRunIndex + 1} of ${activeDatasetGroup.runs.length}`
                    : 'No runs yet'}
                </span>
              </div>
              <div className="paging-controls">
                <span className="text-muted small">Datasets</span>
                <div className="pager-buttons">
                  <button
                    className="btn btn-sm btn-outline-info"
                    disabled={currentDatasetIndex === 0 || datasetGroups.length === 0}
                    onClick={() => {
                      setCurrentDatasetIndex((prev) => Math.max(0, prev - 1))
                      setCurrentRunIndex(0)
                    }}
                    aria-label="Previous dataset"
                  >
                    <i className="fa-solid fa-chevron-left" />
                  </button>
                  <button
                    className="btn btn-sm btn-outline-info"
                    disabled={datasetGroups.length === 0 || currentDatasetIndex >= datasetGroups.length - 1}
                    onClick={() => {
                      setCurrentDatasetIndex((prev) => Math.min(datasetGroups.length - 1, prev + 1))
                      setCurrentRunIndex(0)
                    }}
                    aria-label="Next dataset"
                  >
                    <i className="fa-solid fa-chevron-right" />
                  </button>
                </div>
                <span className="text-muted small">
                  {datasetGroups.length > 0
                    ? `Dataset ${currentDatasetIndex + 1} of ${datasetGroups.length}`
                    : 'No datasets yet'}
                </span>
              </div>
            </div>
          </div>
          <div className="ground-truth-preview text-start">
            <div className="result-preview-header">
              <div className="d-flex align-items-center gap-2 flex-wrap">
                <span className="badge bg-success text-dark text-uppercase">Ground Truth</span>
                <h5 className="mb-0">Reference Dataset</h5>
                {activeGroundTruthEntry && (
                  <span className="badge bg-secondary text-uppercase">
                    {activeGroundTruthEntry.file?.name?.split('.').pop() || 'file'}
                  </span>
                )}
              </div>
            </div>
            <div className="ground-truth-preview-body">
              {activeGroundTruthEntry ? (
                activeGroundTruthPreview ? (
                  <pre>{activeGroundTruthPreview}</pre>
                ) : (
                  <p className="text-muted mb-0">Loading preview...</p>
                )
              ) : (
                <p className="text-muted mb-0">
                  No ground-truth dataset available for the current pair. Please ensure a matching *_gt.csv or
                  *_gt.json is provided.
                </p>
              )}
            </div>
          </div>
          <div className="result-preview text-start">
            <div className="result-preview-header">
              <div className="d-flex align-items-center gap-2 flex-wrap">
                <span className="badge bg-secondary text-uppercase">
                  Construct: {activeResult?.name || activeDatasetGroup?.name || target.datasets[0]?.name || 'N/A'}
                </span>
                <h5 className="mb-0">Final Dataset</h5>
                {download.url && <span className="badge bg-info text-dark">Preview</span>}
              </div>
            </div>
            {activeResult && (
              <p className="text-muted small mb-2">
                Dataset {currentDatasetIndex + 1} of {datasetGroups.length}
                {activeDatasetGroup?.runs.length > 1 && ` · Run ${currentRunIndex + 1} of ${activeDatasetGroup.runs.length}`}:
                {' '}
                <strong>{activeResult.name}</strong>
              </p>
            )}
            <div className="result-preview-body">
            {resultPreview ? (
              <pre>{resultPreview}</pre>
            ) : (
              <p className="text-muted mb-0">No result available yet. Please start the pipeline.</p>
            )}
            </div>
          </div>
          <div className="result-evaluation text-start">
            <h5 className="mb-2">Evaluation</h5>
            {integrationDecision ? (
              <>
                <p className="mb-1">
                  <strong>Decision:</strong>{' '}
                  {integrationDecision === 'integrate'
                    ? 'Integration proposed'
                    : 'Integration declined'}
                </p>
                {integrationReason && (
                  <p className="text-muted small mb-2">{integrationReason}</p>
                )}
              </>
            ) : (
              <p className="text-muted mb-2">No evaluation available yet.</p>
            )}
            {evaluation ? (
              <div className="mt-3">
                {evaluation.error && (
                  <p className="text-warning small mb-2">Evaluation failed: {evaluation.error}</p>
                )}
                <div className="metric-group">
                  <h6 className="mb-2">Schema-level metrics</h6>
                  <ul className="mb-2 small">
                    <li>Precision: {formatMetric(evaluation.schema_metrics?.precision)}</li>
                    <li>Recall: {formatMetric(evaluation.schema_metrics?.recall)}</li>
                    <li>F1: {formatMetric(evaluation.schema_metrics?.f1)}</li>
                  </ul>
                </div>
                <div className="metric-group">
                  <h6 className="mb-2">Data-level metrics</h6>
                  <ul className="mb-0 small">
                    <li>Data-level score: {formatMetric(evaluation.data_metrics?.overall_quality)}</li>
                    <li>Category accuracy: {formatMetric(evaluation.data_metrics?.category_accuracy)}</li>
                    <li>Macro-F1: {formatMetric(evaluation.data_metrics?.macro_f1)}</li>
                    <li>Semantic similarity: {formatMetric(evaluation.data_metrics?.semantic_similarity)}</li>
                    <li>Numeric similarity: {formatMetric(evaluation.data_metrics?.numeric_similarity)}</li>
                  </ul>
                </div>
              </div>
            ) : (
              <p className="text-muted small mb-0">
                No evaluation metrics returned. Ensure evaluation is enabled and a matching ground truth is
                available for the selected target dataset.
              </p>
            )}
          </div>
          <div className="aggregated-evaluation text-start">
            <div className="d-flex align-items-center justify-content-between flex-wrap gap-2 mb-2">
              <h5 className="mb-0">Aggregated Evaluation</h5>
              <span className="badge bg-info text-dark">
                Runs tracked: {aggregatedRunEvaluations.length || '0'}
              </span>
            </div>
            <p className="text-muted small mb-3">
              View averaged metrics across all runs and for each run individually.
            </p>
            <div className="overall-aggregate aggregate-card">
              <div className="d-flex align-items-center justify-content-between flex-wrap gap-2 mb-2">
                <h6 className="mb-0">All runs</h6>
                <span className="badge bg-secondary text-uppercase">
                  {aggregatedEvaluation.datasetsEvaluated} run(s)
                </span>
              </div>
              {aggregatedEvaluation.datasetsEvaluated > 0 ? (
                <>
                  {renderAggregatedMetrics(aggregatedEvaluation)}
                  <div className="aggregated-charts mt-3">
                    <h6 className="mb-2">Visualizations</h6>
                    {aggregatedCharts.loading ? (
                      <p className="text-muted small mb-2">Loading charts...</p>
                    ) : aggregatedCharts.error ? (
                      <p className="text-warning small mb-2">
                        Charts could not be loaded: {aggregatedCharts.error}
                      </p>
                    ) : (
                      <div className="chart-grid">
                        {aggregatedCharts.schemaChart && (
                          <div className="chart-card">
                            <h6 className="mb-2">Schema-level metrics</h6>
                            <img
                              src={`data:image/png;base64,${aggregatedCharts.schemaChart}`}
                              alt="Schema-level metrics chart"
                            />
                          </div>
                        )}
                        {aggregatedCharts.dataChart && (
                          <div className="chart-card">
                            <h6 className="mb-2">Data-level metrics</h6>
                            <img
                              src={`data:image/png;base64,${aggregatedCharts.dataChart}`}
                              alt="Data-level metrics chart"
                            />
                          </div>
                        )}
                        {!aggregatedCharts.schemaChart && !aggregatedCharts.dataChart && (
                          <p className="text-muted small mb-0">No charts available.</p>
                        )}
                      </div>
                    )}
                  </div>
                </>
              ) : (
                <p className="text-muted small mb-0">
                  No aggregated metrics available yet. Please start a run with evaluation enabled.
                </p>
              )}
            </div>
            <div className="run-aggregates mt-3">
              <div className="d-flex align-items-center justify-content-between flex-wrap gap-2 mb-2">
                <h6 className="mb-0">Per run</h6>
                <span className="badge bg-dark">{aggregatedRunEvaluations.length} run(s)</span>
              </div>
              {aggregatedRunEvaluations.length > 0 ? (
                <div className="run-aggregate-grid">
                  {aggregatedRunEvaluations.map(({ runNumber, evaluation: runEval }) => (
                    <div className="aggregate-card" key={`run-aggregate-${runNumber}`}>
                      <div className="d-flex align-items-center justify-content-between flex-wrap gap-2 mb-1">
                        <h6 className="mb-0">Run {runNumber}</h6>
                        <span className="badge bg-secondary text-uppercase">
                          {runEval.datasetsEvaluated} dataset pair(s)
                        </span>
                      </div>
                      {runEval.datasetsEvaluated > 0 ? (
                        renderAggregatedMetrics(runEval)
                      ) : (
                        <p className="text-muted small mb-0">No evaluations recorded for this run.</p>
                      )}
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-muted small mb-0">No runs have been evaluated yet.</p>
              )}
            </div>
          </div>
          <div className="result-log text-start">
            <h6 className="mb-2">Log</h6>
            <div className="log-body">
              {runLog.length > 0 ? (
                <ul className="mb-0">
                  {runLog.map((entry, idx) => (
                    <li key={`${entry}-${idx}`}>{entry}</li>
                  ))}
                </ul>
              ) : (
                <p className="text-muted mb-0">No log entries recorded yet.</p>
              )}
            </div>
          </div>
          <button
            className="btn btn-tron mt-auto"
            disabled={!download.url}
            onClick={() => {
              if (download.url) {
                const a = document.createElement('a')
                a.href = download.url
                a.download = download.filename
                a.click()
              }
            }}
          >
            <i className="fa-solid fa-download me-2" />Download
          </button>
        </div>
      </div>

      {showContextModal && (
        <div className="modal-backdrop">
          <div className="modal-content-box">
            <h4 className="mb-3">Context selection</h4>
            <p className="text-muted">
              Choose whether to run without context information or use automatically detected descriptions
              or semantic models when available.
            </p>
            <div className="form-check">
              <input
                className="form-check-input"
                type="radio"
                name="contextOption"
                id="context-none"
                value="none"
                checked={selectedContext === 'none'}
                onChange={(e) => setSelectedContext(e.target.value)}
              />
              <label className="form-check-label" htmlFor="context-none">
                No context information
              </label>
            </div>
            <div className="form-check">
              <input
                className="form-check-input"
                type="radio"
                name="contextOption"
                id="context-description"
                value="description"
                checked={selectedContext === 'description'}
                onChange={(e) => setSelectedContext(e.target.value)}
                disabled={!availableContext.description}
              />
              <label className="form-check-label" htmlFor="context-description">
                Use textual descriptions
              </label>
            </div>
            <div className="form-check">
              <input
                className="form-check-input"
                type="radio"
                name="contextOption"
                id="context-semantic"
                value="semantic"
                checked={selectedContext === 'semantic'}
                onChange={(e) => setSelectedContext(e.target.value)}
                disabled={!availableContext.semantic}
              />
              <label className="form-check-label" htmlFor="context-semantic">
                Use semantic models
              </label>
            </div>
            <div className="form-check mt-3">
              <input
                className="form-check-input"
                type="checkbox"
                id="enable-evaluation"
                checked={evaluationRequested}
                onChange={(e) => setEvaluationRequested(e.target.checked)}
                disabled={!evaluationEnabled}
              />
              <label className="form-check-label" htmlFor="enable-evaluation">
                Run evaluation against detected Ground Truth
              </label>
              {!evaluationEnabled && (
                <p className="text-muted small mb-0">
                  Upload source files (ideally as a folder) that include *_gt.csv or *_gt.json files to enable
                  evaluation.
                </p>
              )}
            </div>
            <div className="d-flex justify-content-end gap-2 mt-3">
              <button
                className="btn btn-outline-secondary"
                onClick={() => setShowContextModal(false)}
                disabled={isProcessing}
              >
                Cancel
              </button>
              <button className="btn btn-tron" onClick={processPairs} disabled={isProcessing}>
                Start
              </button>
            </div>
          </div>
        </div>
      )}

      <svg className="arrow-canvas">
        <defs>
          <marker id="arrowhead" markerWidth="10" markerHeight="7" refX="10" refY="3.5" orient="auto">
            <polygon points="0 0, 10 3.5, 0 7" fill="#00e5ff" />
          </marker>
        </defs>
        <polyline
          id="arrow-source"
          points={arrows.source}
          fill="none"
          stroke="#00e5ff"
          strokeWidth="2"
          markerEnd="url(#arrowhead)"
        />
        <polyline
          id="arrow-target"
          points={arrows.target}
          fill="none"
          stroke="#00e5ff"
          strokeWidth="2"
          markerEnd="url(#arrowhead)"
        />
        <polyline
          id="arrow-ground-truth"
          points={arrows.groundTruth}
          fill="none"
          stroke="#00e5ff"
          strokeWidth="2"
          markerEnd="url(#arrowhead)"
        />
        <line
          id="arrow-down"
          x1={arrows.down.x1}
          y1={arrows.down.y1}
          x2={arrows.down.x2}
          y2={arrows.down.y2}
          stroke="#00e5ff"
          strokeWidth="2"
          markerEnd="url(#arrowhead)"
        />
      </svg>
    </div>
  )
}

export default App
