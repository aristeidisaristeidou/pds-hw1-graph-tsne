#!/usr/bin/env bash
# envcheck.sh -- είναι το μηχάνημα έτοιμο για μέτρηση; (WSL2 σε Windows, βλ. CLAUDE.md, Παγίδες)
#
#   scripts/envcheck.sh          τυπώνει μία γραμμή και επιστρέφει 0 αν όλα είναι εντάξει
#   scripts/envcheck.sh -v       και τις 6 διεργασίες των Windows με το περισσότερο CPU
#
# Ελέγχει, με μία κλήση στο PowerShell (~2 s):
#   load   φόρτος όλου του επεξεργαστή στα Windows (%), μετρημένος σε ~1 s· πρέπει < MAXLOAD
#          (προεπιλογή 15). Όσο τρέχει ο έλεγχος δεν τρέχει δική μας μέτρηση, άρα ό,τι φαίνεται
#          είναι άλλες διεργασίες (π.χ. antivirus: ~370% CPU σε αδράνεια, 27/11).
#   power  το ενεργό Power Mode στην πρίζα: πρέπει Best performance (ded574b5-...).
#   ac     /sys/class/power_supply/AC1/online = 1 (στην πρίζα).
#   vmmem  προτεραιότητα της vmmemWSL (η εικονική μηχανή του WSL): 13 = High. Χάνεται όταν
#          ξαναξεκινήσει το WSL· τότε ο χρήστης τη βάζει ξανά (PowerShell ως διαχειριστής).
#   state  awake ή standby: το τελευταίο από τα events 506 (μπαίνει σε Modern Standby) / 507
#          (βγαίνει) του System log. 27/11: ο χρήστης κατέβασε την οθόνη (03:20, Modern Standby,
#          οι μετρήσεις συνέχισαν), και στις 03:28 το AsusOptimization.exe (λογισμικό της ASUS)
#          ζήτησε αναστολή (SetSuspendState): ύπνος ως τις 09:49, η μέτρηση της στιγμής χάλασε.
# Η γραμμή που τυπώνεται μπαίνει στο log των μετρήσεων.
set -u
# Σε άλλο μηχάνημα (κανονικό Linux, όχι WSL2 σε Windows) οι έλεγχοι αυτοί δεν υπάρχουν: χωρίς αυτή τη
# γραμμή ο έλεγχος θα αποτύγχανε πάντα και οι σαρώσεις θα περίμεναν μία ώρα ανά γράφημα (29/11, για να
# μπορεί κάποιος άλλος να ξανατρέξει τις μετρήσεις, README). Εκεί ευθύνη του να έχει ήσυχο μηχάνημα.
if ! command -v powershell.exe > /dev/null 2>&1; then
  echo "env $(date +%H:%M:%S) not WSL2 on Windows: checks skipped OK"
  exit 0
fi
# ENVCHECK=0: όποιος τρέχει τις σαρώσεις αποφασίζει μόνος του να μη γίνουν οι έλεγχοι (π.χ. σε άλλο WSL2,
# όπου η προτεραιότητα της vmmemWSL ή το Power Mode δεν είναι ρυθμισμένα όπως στο δικό μας λάπτοπ).
if [ "${ENVCHECK:-1}" = 0 ]; then
  echo "env $(date +%H:%M:%S) ENVCHECK=0: checks skipped OK"
  exit 0
fi
MAXLOAD=${MAXLOAD:-15}
BEST=ded574b5-45a0-4f42-8737-46345c09c238
verbose=0; [ -n "${1:-}" ] && verbose=1
# Το κείμενο του PowerShell σε μονά εισαγωγικά της bash (χωρίς επεκτάσεις)· ο διακόπτης -v μπαίνει
# ως πρώτη εντολή ($verbose = 0 ή 1).
ps_cmd='$l = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
$s = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes").ActiveOverlayAcPowerScheme
$v = (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq "vmmemWSL" } | Select-Object -First 1).Priority
$e = (Get-WinEvent -FilterHashtable @{LogName="System"; Id=506,507} -MaxEvents 1 -ErrorAction SilentlyContinue).Id
if ($e -eq 506) { $m = "standby" } else { $m = "awake" }
Write-Output "$l $s $v $m"
if ($verbose -eq 1) {
  Get-CimInstance Win32_PerfFormattedData_PerfProc_Process | Where-Object { $_.Name -ne "_Total" -and $_.Name -ne "Idle" } |
    Sort-Object PercentProcessorTime -Descending | Select-Object -First 6 Name,PercentProcessorTime | Format-Table -HideTableHeaders
}'
ps_out=$(powershell.exe -NoProfile -Command "\$verbose = $verbose; $ps_cmd" 2>/dev/null | tr -d '\r')
read -r load scheme vprio mstate <<< "$(echo "$ps_out" | head -1)"
ac=$(cat /sys/class/power_supply/AC1/online 2>/dev/null || echo "?")
ok=1
[ -n "${load:-}" ] && [ "$load" -lt "$MAXLOAD" ] 2>/dev/null || ok=0
[ "${scheme:-}" = "$BEST" ] || ok=0
[ "$ac" = 1 ] || ok=0
[ "${vprio:-}" = 13 ] || ok=0
[ "${mstate:-}" = awake ] || ok=0
pm=$([ "${scheme:-}" = "$BEST" ] && echo best || echo "OTHER(${scheme:-?})")
echo "env $(date +%H:%M:%S) load=${load:-?}% power=$pm ac=$ac vmmemWSL=${vprio:-?} state=${mstate:-?} $([ $ok = 1 ] && echo OK || echo NOT-OK)"
[ -n "${1:-}" ] && echo "$ps_out" | tail -n +2 | sed '/^\s*$/d'
[ $ok = 1 ]
