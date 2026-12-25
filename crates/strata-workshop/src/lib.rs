//! # strata-workshop
//!
//! The model Workshop: train a LoRA adapter, merge it, convert to GGUF, quantize, and turn the result into something
//! the Strata engine runs — **all in Rust**, with no Python and no shelling out (the owner's rule). Only the llama.cpp
//! *parity oracle* is used as a reference, never to produce a model. This crate is the library; the server routes and
//! jobs go in `am2strata`.
//!
//! Build order (one commit per step): 0 scaffolding + candle training proof, 1 safetensors/GGUF reader, then the
//! quantizer, LoRA train, merge, convert, quantize, ONNX, GGUF→safetensors, strata-ready, dataset, API. See
//! `docs/MODEL-WORKSHOP-PLAN.md`.

//! Capabilities: a 16-bit base trains (LoRA adapters, merged into the base), converts to GGUF, and quantizes. Training a
//! **4-bit** base is not ready — [`QLORA_READY`] records that so nothing pretends it trains on 4-bit bases today.
pub const QLORA_READY: bool = false;

pub mod chatdata;
pub mod clean;
pub mod checkpoint;
pub mod convert;
pub mod dataset;
pub mod drishti;
pub mod export_mmproj;
pub mod render_pages;
pub mod export_moe;
pub mod finetune;
pub mod import;
pub mod datagen;
pub mod private_data;
pub mod private_import;
pub mod private_review;
pub mod recipes;
pub mod regress;
pub mod engine;
pub mod gradetrain;
pub mod sandbox;
pub mod layer_stream;
pub mod library;
pub mod lora;
pub mod merge;
pub mod model;
pub mod moe_init;
pub mod mula;
pub mod mxfp4;
pub mod naming;
pub mod packing;
pub mod profile;
pub mod quantize_gguf;
pub mod safetensors_io;
pub mod soup;
pub mod st_writer;
pub mod abliterate;
pub mod carry;
pub mod refusal_check;
pub mod train;
pub mod testmodel;
