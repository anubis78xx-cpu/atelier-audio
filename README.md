# Atelier Audio

Un studio pour restaurer et masteriser sa musique, pensé d'abord pour les vinyles et les cassettes. Import, Nettoyage, Mastering, Export.

- **Analyse automatique** qui choisit les bons modules et leurs réglages.
- **Restauration** : clics, craquements, souffle, bruit de surface, ronflement, bourdonnement secteur, saturation, dé-esseur.
- **Mastering** : égaliseur graphique 31 bandes, largeur stéréo, volume normalisé avec limiteur, morceau de référence (Match EQ).
- **Écoute A/B** instantanée : original, restauré, ce qui est retiré.
- **Spectrogramme** avec gomme spectrale, zoom, annuler et rétablir.
- **Enregistrement** d'une platine ou de toute entrée de la carte son (WAV 24 bits).
- **Découpage** : détection des silences, une piste par morceau.
- **Pistes séparées** : voix, batterie, basse et autres instruments (Demucs).
- **Export** par lots en FLAC, WAV ou MP3, avec les tags d'origine.

## Installer

Téléchargez le zip dans la page **Releases**, décompressez-le et lancez `AtelierAudio.exe`.

## Lancer depuis le code

```
pip install pywebview numpy scipy imageio-ffmpeg sounddevice pillow demucs torch
python app.py [fichiers ou dossiers]
```

Construire : `python build_exe.py` (PyInstaller, dossier complet).

## Licence

MIT, voir `LICENSE`. Demucs (séparation des instruments) est sous licence MIT, ffmpeg sous LGPL/GPL.
