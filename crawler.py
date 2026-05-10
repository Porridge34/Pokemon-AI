import os
from icrawler.builtin import BingImageCrawler
from PIL import Image
import time
import json

def scrape_generation(firstPokemon, lastPokemon, pokemonJSON, directory):
    gen_list = []
    search_terms = ["", "fan art", "anime", "line art"]
    found_first = False
    for pokemon in pokemonJSON:
        if 'Mega' in pokemon['name']:
            continue
        elif found_first and pokemon['name'] != lastPokemon:
            gen_list.append(pokemon['name'])
        elif lastPokemon == pokemon['name']:
            gen_list.append(pokemon['name'])
            break
        elif firstPokemon == pokemon['name']:
            found_first = True
            gen_list.append(pokemon['name'])
    
    if not os.path.exists(directory):
        os.makedirs(directory)

    for pokemon in gen_list:
        pokemon_dir = os.path.join(directory, pokemon)
        if not os.path.exists(pokemon_dir):
            os.makedirs(pokemon_dir)
        
        crawler = BingImageCrawler(storage = {'root_dir': pokemon_dir})

        offset = 0
        for term in search_terms:
            crawler.crawl(
                keyword = f"{pokemon} {term} pokemon",
                max_num = 20,
                file_idx_offset = offset
            )
            offset += 20
            time.sleep(1)
        
        for filename in os.listdir(pokemon_dir):
            if not filename.lower().endswith('.png'):
                old = os.path.join(pokemon_dir, filename)
                new = os.path.splitext(old)[0] + ".png"

            try:
                with Image.open(old) as img:
                    img.convert('RGBA').save(new, "PNG")
                os.remove(old)
            except Exception as e:
                print(f"file {filename} failed to convert {e}")

def main():
    data = None
    with open('pokemon.json') as f:
        data = json.load(f)
    scrape_generation("Bulbasaur", "Mewtwo", data, "gen1_pokemon")

main()
