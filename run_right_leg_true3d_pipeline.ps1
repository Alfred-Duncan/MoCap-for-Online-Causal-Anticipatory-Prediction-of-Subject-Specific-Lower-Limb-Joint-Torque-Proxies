$ErrorActionPreference = "Stop"

$flowDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = "python"
if (Test-Path "D:\Anaconda\python.exe") {
    $python = "D:\Anaconda\python.exe"
}

Push-Location $flowDir
try {
    & $python "right_leg_true3d_preprocess.py"
    & $python "right_leg_true3d_dh_ik.py"
    & $python "right_leg_true3d_lagrange_jtf_torque.py"
}
finally {
    Pop-Location
}
