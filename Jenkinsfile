// RVCE MLOps CI pipeline (real Jenkins). Runs on the `mac-host` agent against the project working
// tree (RVCE_PROJECT_ROOT), using the project venv. Every stage runs real commands.
pipeline {
    agent { label 'mac-host' }
    options {
        skipDefaultCheckout()
        timeout(time: 30, unit: 'MINUTES')
        buildDiscarder(logRotator(numToKeepStr: '100'))
    }
    environment {
        PY = "${env.RVCE_PROJECT_ROOT}/.venv/bin/python"
        PYTHONUNBUFFERED = '1'
    }
    stages {
        stage('Checkout info') {
            steps {
                dir(env.RVCE_PROJECT_ROOT) {
                    sh '''
                        echo "Project: $(pwd)"
                        git log -1 --format='Revision %H (%an): %s'
                        echo "Uncommitted files: $(git status --porcelain | wc -l | tr -d ' ')"
                    '''
                }
            }
        }
        stage('Environment') {
            steps {
                dir(env.RVCE_PROJECT_ROOT) {
                    sh '"$PY" -c "import sys, sklearn, pandas, clearml, fastapi; print(sys.version.split()[0], sklearn.__version__, pandas.__version__, clearml.__version__, fastapi.__version__)"'
                }
            }
        }
        stage('Code quality') {
            steps {
                dir(env.RVCE_PROJECT_ROOT) {
                    sh '"$PY" -m compileall -q app inference_service mlops_clearml mlops_lifecycle dagster_orchestration scripts ci faculty_allocation feature_engineering.py lakefs_versioning.py'
                }
            }
        }
        stage('Tests') {
            steps {
                sh 'mkdir -p "$WORKSPACE/test-reports"'
                dir(env.RVCE_PROJECT_ROOT) {
                    sh '"$PY" -m pytest -q -p no:cacheprovider -W ignore --junitxml="$WORKSPACE/test-reports/pytest.xml"'
                }
            }
            post { always { junit allowEmptyResults: false, testResults: 'test-reports/*.xml' } }
        }
        stage('ClearML pipeline + Grafana') {
            parallel {
                stage('ClearML DAG') {
                    steps {
                        dir(env.RVCE_PROJECT_ROOT) {
                            sh '"$PY" -c "from mlops_clearml.config import load_config; c = load_config(); print(c[\'clearml\'][\'pipeline_name\'], list(c[\'models\']))"'
                        }
                    }
                }
                stage('Grafana dashboard') {
                    steps {
                        dir(env.RVCE_PROJECT_ROOT) {
                            sh '"$PY" infra/monitoring/grafana/build_dashboard.py'
                        }
                    }
                }
            }
        }
        stage('Docker image') {
            steps {
                dir(env.RVCE_PROJECT_ROOT) {
                    sh 'docker build -q -f Dockerfile.inference -t "rvce-inference:jenkins-${BUILD_NUMBER}" -t rvce-inference:jenkins-latest .'
                }
            }
        }
        stage('Archive reports') {
            steps {
                sh '''
                    mkdir -p "$WORKSPACE/reports"
                    cd "$RVCE_PROJECT_ROOT"
                    for f in reports/drift_degradation/mae_and_drift_vs_severity.png reports/drift_degradation/results.csv \
                             reports/model_testing/summary.json infra/monitoring/grafana/dashboards/rvce-inference.json; do
                        [ -f "$f" ] && cp "$f" "$WORKSPACE/reports/" || true
                    done
                '''
                archiveArtifacts artifacts: 'reports/*, test-reports/*.xml', allowEmptyArchive: true
            }
        }
    }
    post {
        success { echo 'All stages passed.' }
        failure { echo 'Pipeline failed: see the failing stage and the JUnit report.' }
    }
}
