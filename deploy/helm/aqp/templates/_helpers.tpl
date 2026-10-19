{{/* Chart name */}}
{{- define "aqp.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{/* Fully qualified app name */}}
{{- define "aqp.fullname" -}}
{{- if .Values.fullnameOverride -}}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- $name := default .Chart.Name .Values.nameOverride -}}
{{- if contains $name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}
{{- end -}}

{{- define "aqp.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{/* Selector labels. Call with (dict "ctx" . "component" "api") */}}
{{- define "aqp.selectorLabels" -}}
app.kubernetes.io/name: {{ include "aqp.name" .ctx }}
app.kubernetes.io/instance: {{ .ctx.Release.Name }}
app.kubernetes.io/component: {{ .component }}
{{- end -}}

{{/* Common labels. Call with (dict "ctx" . "component" "api") */}}
{{- define "aqp.labels" -}}
helm.sh/chart: {{ include "aqp.chart" .ctx }}
{{ include "aqp.selectorLabels" . }}
app.kubernetes.io/version: {{ .ctx.Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .ctx.Release.Service }}
{{- end -}}

{{- define "aqp.serviceAccountName" -}}
{{- if .Values.serviceAccount.create -}}
{{- default (include "aqp.fullname" .) .Values.serviceAccount.name -}}
{{- else -}}
{{- default "default" .Values.serviceAccount.name -}}
{{- end -}}
{{- end -}}

{{- define "aqp.image" -}}
{{- printf "%s:%s" .Values.image.repository (default .Chart.AppVersion .Values.image.tag) -}}
{{- end -}}

{{- define "aqp.secretName" -}}
{{- default (printf "%s-secrets" (include "aqp.fullname" .)) .Values.existingSecret -}}
{{- end -}}

{{- define "aqp.configMapName" -}}
{{- printf "%s-config" (include "aqp.fullname" .) -}}
{{- end -}}

{{- define "aqp.ollamaUrl" -}}
{{- if .Values.ollama.enabled -}}
{{- printf "http://%s-ollama:11434" (include "aqp.fullname" .) -}}
{{- else -}}
{{- .Values.externalOllama.url -}}
{{- end -}}
{{- end -}}

{{- define "aqp.storeUrl" -}}
{{- if .Values.minio.enabled -}}
{{- printf "s3://%s/store" .Values.minio.bucket -}}
{{- else -}}
{{- required "externalObjectStore.storeUrl is required when minio.enabled=false" .Values.externalObjectStore.storeUrl -}}
{{- end -}}
{{- end -}}

{{- define "aqp.s3Endpoint" -}}
{{- if .Values.minio.enabled -}}
{{- printf "http://%s-minio:9000" (include "aqp.fullname" .) -}}
{{- else -}}
{{- .Values.externalObjectStore.endpointUrl -}}
{{- end -}}
{{- end -}}

{{/* Pod-level security context shared by all AQP workloads */}}
{{- define "aqp.podSecurityContext" -}}
{{- toYaml .Values.podSecurityContext -}}
{{- end -}}

{{/* Container-level security context: read-only root, no caps, no privilege escalation */}}
{{- define "aqp.containerSecurityContext" -}}
allowPrivilegeEscalation: false
readOnlyRootFilesystem: true
capabilities:
  drop: ["ALL"]
{{- end -}}

{{/* Env shared by api / cronjobs / hook jobs. Secret values come from envFrom (see aqp.envFrom). */}}
{{- define "aqp.env" -}}
- {name: HOME, value: /tmp}
- {name: XDG_CACHE_HOME, value: /tmp/cache}
- {name: MPLCONFIGDIR, value: /tmp/mpl}
- {name: AQP_ENV, value: {{ .Values.app.env | quote }}}
- {name: AQP_LOG_LEVEL, value: {{ .Values.app.logLevel | quote }}}
- {name: AQP_LOG_JSON, value: "true"}
- {name: AQP_CONFIG_DIR, value: /etc/aqp/config}
- {name: AQP_DATA_DIR, value: /app/var/data}
- {name: AQP_STORE_URL, value: {{ include "aqp.storeUrl" . | quote }}}
- {name: AWS_DEFAULT_REGION, value: {{ .Values.externalObjectStore.region | quote }}}
{{- $ep := include "aqp.s3Endpoint" . }}
{{- if $ep }}
- {name: AWS_ENDPOINT_URL, value: {{ $ep | quote }}}
- {name: FSSPEC_S3_ENDPOINT_URL, value: {{ $ep | quote }}}
{{- end }}
- {name: AQP_OLLAMA_BASE_URL, value: {{ include "aqp.ollamaUrl" . | quote }}}
- {name: AQP_REQUIRE_ORDER_APPROVAL, value: {{ .Values.app.requireOrderApproval | quote }}}
- {name: AQP_BROKER, value: {{ .Values.app.broker | quote }}}
- {name: AQP_LLM_DAILY_BUDGET_USD, value: {{ .Values.app.llmDailyBudgetUsd | quote }}}
- {name: AQP_SEC_USER_AGENT, value: {{ .Values.app.secUserAgent | quote }}}
{{- with .Values.app.extraEnv }}
{{ toYaml . }}
{{- end }}
{{- end -}}

{{- define "aqp.envFrom" -}}
- secretRef:
    name: {{ include "aqp.secretName" . }}
{{- end -}}

{{- define "aqp.volumeMounts" -}}
- {name: tmp, mountPath: /tmp}
- {name: var, mountPath: /app/var}
- {name: config, mountPath: /etc/aqp/config, readOnly: true}
{{- end -}}

{{- define "aqp.volumes" -}}
- name: tmp
  emptyDir: {sizeLimit: 512Mi}
- name: var
  emptyDir: {sizeLimit: {{ .Values.scratch.sizeLimit | quote }}}
- name: config
  configMap:
    name: {{ include "aqp.configMapName" . }}
{{- end -}}
