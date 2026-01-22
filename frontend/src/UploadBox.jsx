import { useMemo, useState } from 'react'

const stripExtension = (filename = '') => filename.replace(/\.[^/.]+$/, '')

const normalizeDatasetName = (baseName = '') => baseName.replace(/_gt$/i, '')

function UploadBox({ title, onChange, containerId, allowGroundTruth = true, maxDatasets = Infinity }) {
  const [datasets, setDatasets] = useState([])

  const hasDescriptions = useMemo(() => datasets.some((item) => item.description), [datasets])
  const hasSemantics = useMemo(() => datasets.some((item) => item.semantic), [datasets])

  const notifyChange = (items, mode = 'file', detectedGroundTruths = []) => {
    const flags = {
      hasDescriptions: items.some((item) => item.description),
      hasSemantics: items.some((item) => item.semantic),
    }
    if (onChange) {
      onChange({ mode, datasets: items, groundTruths: detectedGroundTruths, ...flags })
    }
  }

  const parseFiles = (fileList) => {
    const grouped = new Map()
    const groundTruthMap = new Map()
    Array.from(fileList || []).forEach((file) => {
      const lower = file.name.toLowerCase()
      const base = stripExtension(file.name)
      const normalizedBase = normalizeDatasetName(base)
      const current = grouped.get(normalizedBase) || { name: normalizedBase }
      const isGroundTruth = allowGroundTruth && /_gt$/i.test(base)
      if (isGroundTruth && (lower.endsWith('.csv') || lower.endsWith('.json'))) {
        groundTruthMap.set(normalizedBase, file)
      } else if (lower.endsWith('.csv') || lower.endsWith('.json')) {
        grouped.set(normalizedBase, {
          ...current,
          dataset: file,
          extension: lower.split('.').pop(),
        })
      } else if (lower.endsWith('.txt')) {
        grouped.set(normalizedBase, { ...current, description: file })
      } else if (lower.endsWith('.ttl')) {
        grouped.set(normalizedBase, { ...current, semantic: file })
      }
    })

    const sortedDatasets = Array.from(grouped.values())
      .filter((item) => item.dataset)
      .sort((a, b) => a.name.localeCompare(b.name))

    const limitedDatasets = sortedDatasets.slice(0, Math.max(1, maxDatasets))
    const limitedDatasetNames = new Set(limitedDatasets.map((item) => item.name))

    const datasets = limitedDatasets.map((item) => ({
      ...item,
      groundTruth: groundTruthMap.get(item.name) || null,
    }))

    const detectedGroundTruths = Array.from(groundTruthMap.entries())
      .filter(([name]) => limitedDatasetNames.has(name))
      .map(([name, file]) => ({ name, file }))
      .sort((a, b) => a.name.localeCompare(b.name))

    return { datasets, detectedGroundTruths }
  }

  const handleFiles = (event) => {
    const fileList = event.target.files
    const { datasets: items, detectedGroundTruths } = parseFiles(fileList)
    const isFolder = Array.from(fileList || []).some(
      (file) => file.webkitRelativePath && file.webkitRelativePath.includes('/'),
    )
    const mode = isFolder ? 'folder' : 'file'
    setDatasets(items)
    notifyChange(items, mode, detectedGroundTruths)
  }

  return (
    <div className="box" id={containerId}>
      <h3 className="text-center mb-3">{title}</h3>
      <div className="mb-3">
        <label className="form-label">Choose dataset files or a folder</label>
        <input
          type="file"
          multiple
          accept=".csv,.json,.txt,.ttl"
          className="form-control"
          onChange={handleFiles}
          webkitdirectory="true"
          directory="true"
        />
        <p className="small text-muted mb-0 mt-1">
          CSV/JSON files are treated as datasets. Matching TXT and TTL files with the same name
          are automatically detected as descriptions or semantic models.
        </p>
      </div>
      <div className="dataset-summary">
        {datasets.length > 0 ? (
          <ul className="dataset-list">
            {datasets.map((item) => (
              <li key={item.name}>
                <strong>{item.name}</strong>
                <span className="ms-2 badge bg-secondary text-uppercase">{item.extension || 'file'}</span>
                {item.groundTruth && <span className="ms-2 badge bg-success">GT</span>}
                {item.description && <span className="ms-2 badge bg-info text-dark">TXT</span>}
                {item.semantic && <span className="ms-2 badge bg-warning text-dark">TTL</span>}
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-muted mb-0">No datasets detected yet.</p>
        )}
      </div>
    </div>
  )
}

export default UploadBox

