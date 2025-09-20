import pandas as pd
from geopy.geocoders import Nominatim


file_path = "C:\Users\saurashis bose\Desktop\WebProjects\Hackoasis2025\ML\pred_irrigation_next_year_by_state.csv"
df = pd.read_csv(file_path)


def get_state(lat, lon):
    geolocator = Nominatim(user_agent="hackoasis")
    location = geolocator.reverse((lat, lon), exactly_one=True)
    if location is not None:
        address = location.raw.get('address', {})
        return address.get('state', None)
    return None

lat = float(input("Enter latitude: "))
lon = float(input("Enter longitude: "))

state_name = get_state(lat, lon)
if state_name:
    print(f"Detected State: {state_name}")
    
    row = df[df['state'].str.lower() == state_name.lower()]
    if not row.empty:
        value = row.iloc[0, 2]
        print({value})
    else:
        print("State not found in the dataset.")
else:
    print("Could not detect state from coordinates.")