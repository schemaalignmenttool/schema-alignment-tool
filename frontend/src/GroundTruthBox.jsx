import React from 'react'

function GroundTruthBox({ detectedGroundTruths, isFolderUpload, containerId }) {
  const hasGroundTruths = Array.isArray(detectedGroundTruths) && detectedGroundTruths.length > 0

  return (
    <div className="box" id={containerId}>
      <h3 className="text-center mb-3">Ground Truth</h3>
      <div className="mb-3 text-start">
        <p className="text-muted mb-2">
          Ground Truth files are detected automatically when a source folder contains files that end with
          <code className="mx-1">_gt.csv</code>
          or
          <code className="mx-1">_gt.json</code>.
        </p>
        {hasGroundTruths ? (
          <ul className="dataset-list">
            {detectedGroundTruths.map((entry) => (
              <li key={entry.name}>
                <strong>{entry.name}</strong>
                <span className="ms-2 badge bg-success text-dark">GT</span>
                <span className="ms-2 badge bg-secondary text-uppercase">
                  {entry.file?.name?.split('.').pop() || 'file'}
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="text-muted mb-0">
            {isFolderUpload
              ? 'No matching Ground Truth detected yet. Ensure source files follow the *_gt.csv or *_gt.json pattern.'
              : 'Upload a source folder to enable automatic Ground Truth detection.'}
          </p>
        )}
      </div>
    </div>
  )
}

export default GroundTruthBox
