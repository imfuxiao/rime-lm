cmake_minimum_required(VERSION 3.16)
project(rime-lm LANGUAGES CXX)

set(plugin_name rime-lm PARENT_SCOPE)
set(plugin_deps ${rime_library} PARENT_SCOPE)
