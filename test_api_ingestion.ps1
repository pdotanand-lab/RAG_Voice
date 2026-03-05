# PowerShell test script for RAG ingestion API endpoints
# Assumes the FastAPI server is running on http://localhost:8000

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "RAG INGESTION API TESTS" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host ""

# Check if server is running
Write-Host "1. Testing root endpoint..." -ForegroundColor Yellow
try {
    $response = Invoke-RestMethod -Uri "http://localhost:8000/" -Method Get
    $response | ConvertTo-Json
} catch {
    Write-Host "Error: Server not running or not accessible" -ForegroundColor Red
    Write-Host "Start the server with: python app/main.py" -ForegroundColor Yellow
    exit 1
}
Write-Host ""

# Health check
Write-Host "2. Testing health endpoint..." -ForegroundColor Yellow
try {
    $response = Invoke-RestMethod -Uri "http://localhost:8000/api/v1/health" -Method Get
    $response | ConvertTo-Json
} catch {
    Write-Host "Error: $($_.Exception.Message)" -ForegroundColor Red
}
Write-Host ""

# Ingest documents
Write-Host "3. Ingesting documents from data/raw..." -ForegroundColor Yellow
try {
    $body = @{
        directory = "data/raw"
    } | ConvertTo-Json

    $response = Invoke-RestMethod -Uri "http://localhost:8000/api/v1/ingest" `
        -Method Post `
        -ContentType "application/json" `
        -Body $body

    $response | ConvertTo-Json
} catch {
    Write-Host "Error: $($_.Exception.Message)" -ForegroundColor Red
    if ($_.Exception.Response) {
        $reader = New-Object System.IO.StreamReader($_.Exception.Response.GetResponseStream())
        $reader.BaseStream.Position = 0
        $reader.DiscardBufferedData()
        $responseBody = $reader.ReadToEnd()
        Write-Host "Response body: $responseBody" -ForegroundColor Red
    }
}
Write-Host ""

# Check health again to see updated document count
Write-Host "4. Checking health after ingestion..." -ForegroundColor Yellow
try {
    $response = Invoke-RestMethod -Uri "http://localhost:8000/api/v1/health" -Method Get
    $response | ConvertTo-Json
} catch {
    Write-Host "Error: $($_.Exception.Message)" -ForegroundColor Red
}
Write-Host ""

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "TESTS COMPLETE" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
