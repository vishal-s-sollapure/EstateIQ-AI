import pandas as pd
import os

geo_dir = os.path.join("data", "geospatial")
df_feat = pd.read_csv(os.path.join(geo_dir, "locality_geospatial_features.csv"))
df_metro = pd.read_csv(os.path.join(geo_dir, "metro_stations.csv"))
df_tech = pd.read_csv(os.path.join(geo_dir, "tech_parks.csv"))
df_hosp = pd.read_csv(os.path.join(geo_dir, "hospitals.csv"))

succ = df_feat[df_feat["geocoding_status"] == "SUCCESS"]

print("=== 1. METRO STATION_TYPE & OPERATIONAL_STATUS BREAKDOWN ===")
print(df_metro["station_type"].value_counts(dropna=False).to_string())
print("\nOperational status in metro_stations.csv:")
print(df_metro["operational_status"].value_counts(dropna=False).to_string())

print("\n=== 2. CHECKING ALL SUCCESS MATCHES TO ENTRANCES / SHORT NAMES / DUPLICATES ===")
m_join = succ.merge(df_metro[["osm_id", "station_type", "operational_status", "line_network"]], left_on="nearest_metro_osm_id", right_on="osm_id", how="left")
print("Nearest metro station_type across 211 SUCCESS localities:")
print(m_join["station_type"].value_counts(dropna=False).to_string())
print("\nNearest metro operational_status across 211 SUCCESS localities:")
print(m_join["operational_status"].value_counts(dropna=False).to_string())

# Check how many are entrances or short names
entrances = m_join[m_join["station_type"] == "subway_entrance"][["locality", "nearest_metro_name", "nearest_metro_km"]]
print(f"\nLocalities matched to subway_entrance instead of station ({len(entrances)}):")
if len(entrances): print(entrances.head(25).to_string(index=False))

print("\n=== 3. TECH PARKS FALSE-POSITIVE CHECK (Non-Tech / Recreation / Entrances / Gates) ===")
tech_names = df_tech["name"].astype(str)
print(f"Total tech_parks rows: {len(df_tech)}")
# Check entries without 'tech', 'it ', 'itpl', 'sez', 'business', 'software', 'infotech', 'manyata', 'bagmane', 'ecospace', 'embassy', 'wipro', 'infosys', 'campus', 'tower', 'cyber', 'global', 'ecoworld'
tech_keywords = r"tech|it\s|itpl|sez|business|software|infotech|manyata|bagmane|ecospace|embassy|wipro|infosys|campus|cyber|global|ecoworld|corporate|biotech|startup|innov|sap|intel|oracle|cisco|accenture|capgemini|tcs|ibm|microsoft|google|amazon|flipkart|brigade|prestige|salarpuria|sattva|kalyani|divyasree|cessna|rmz"
suspect_tech = df_tech[~tech_names.str.contains(tech_keywords, case=False, regex=True)][["osm_id", "name", "primary_tag"]]
print(f"Potentially non-IT/noisy tech_park entries ({len(suspect_tech)}):")
if len(suspect_tech): print(suspect_tech.head(30).to_string(index=False))

# Check which SUCCESS localities matched those suspect tech parks
t_join = succ[succ["nearest_tech_park_osm_id"].isin(suspect_tech["osm_id"])][["locality", "nearest_tech_park_name", "nearest_tech_park_km"]]
print(f"\nSUCCESS localities matched to potentially noisy tech_park POIs ({len(t_join)}):")
if len(t_join): print(t_join.to_string(index=False))

print("\n=== 4. HOSPITALS QUALITY CHECK ===")
print("Healthcare type counts:")
print(df_hosp["healthcare_type"].value_counts(dropna=False).to_string())
print("\nEmergency service counts:")
print(df_hosp["emergency_service"].value_counts(dropna=False).to_string())
vet_or_other = df_hosp[df_hosp["name"].astype(str).str.contains(r"vet|animal|pet|dental|eye|optical|ayur|homeo|pharmacy|medical store", case=False, regex=True)]
print(f"\nHospitals matching dental/eye/ayur/vet/pharmacy keywords: {len(vet_or_other)} of {len(df_hosp)}")

print("\n=== 5. CLEAN_LOCALITY VS LOCALITY DIFFS ===")
diffs = df_feat[df_feat["locality"] != df_feat["clean_locality"]][["locality", "clean_locality", "geocoding_status", "frequency"]]
print(f"Rows where locality != clean_locality ({len(diffs)}):")
if len(diffs): print(diffs.to_string(index=False))
