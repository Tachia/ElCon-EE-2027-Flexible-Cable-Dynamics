# Publishing the reviewed package

1. Complete author metadata, fill CITATION.cff.template and rename it CITATION.cff only after its required authors/identifiers are accurate, choose license terms and complete manuscript AI disclosure; confirm any conference anonymity requirements.
2. Create the intended GitHub repository. Unzip the repository archive, commit its contents, and push this tree. Do not commit the data ZIP or the original 4.34 GB archive.
3. Tag the reviewed source and create a GitHub Release. Attach `ElCon_EE_2027_Reproducibility_Data.zip` as a release asset. Record the SHA-256 from the accompanying checksum file.
4. Prefer a versioned research-data deposit for a permanent identifier. Deposit the original full archive there if complete raw state histories are to be shared. Record the source tag, run identity and all checksums.
5. Add the real repository/release/DOI links to the manuscript, supplement and CITATION.cff.template; export a fresh final PDF and check its citations.

GitHub permits regular Git files below 100 MiB and release assets below 2 GiB. The prepared source files and separate data asset are checked against these limits. Official guidance checked 13 December 2026:

- https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github
- https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases

## Public access record

Repository: https://github.com/Tachia/ElCon-EE-2027-Flexible-Cable-Dynamics

Review release: https://github.com/Tachia/ElCon-EE-2027-Flexible-Cable-Dynamics/releases/tag/v1.0.0-review

Data asset: https://github.com/Tachia/ElCon-EE-2027-Flexible-Cable-Dynamics/releases/download/v1.0.0-review/ElCon_EE_2027_Reproducibility_Data.zip

The public review release is supplied for access and verification while the author metadata, license selection and final manuscript declarations await proofreading. The checklist above describes the remaining final-publication workflow. GitHub hosting does not create a DOI or establish permanent archival preservation.
