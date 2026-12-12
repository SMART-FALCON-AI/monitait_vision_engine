{{/* Common labels */}}
{{- define "mve.labels" -}}
app.kubernetes.io/part-of: mve
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- with .Values.site }}
mve.monitait.com/site: {{ . | quote }}
{{- end }}
{{- end }}

{{- define "mve.tag" -}}
{{ .Values.image.tag | default .Chart.AppVersion }}
{{- end }}

{{- define "mve.image" -}}
{{- if .Values.image.registry }}{{ .Values.image.registry }}/{{ end }}{{ .Values.image.mve }}:{{ include "mve.tag" . }}
{{- end }}

{{/*
A data volume: PVC or hostPath depending on persistence.mode.
Usage: {{ include "mve.volume" (dict "root" $ "name" "raw-images" "dir" "raw_images") | nindent 8 }}
*/}}
{{- define "mve.volume" -}}
{{- if eq .root.Values.persistence.mode "hostPath" }}
hostPath:
  path: {{ .root.Values.persistence.hostPathRoot }}/{{ .dir }}
  type: DirectoryOrCreate
{{- else }}
persistentVolumeClaim:
  claimName: mve-{{ .name }}
{{- end }}
{{- end }}

{{/* GPU limit block for a service with .gpu = true */}}
{{- define "mve.gpu" -}}
{{- if .gpu }}
limits:
  nvidia.com/gpu: 1
{{- end }}
{{- end }}
