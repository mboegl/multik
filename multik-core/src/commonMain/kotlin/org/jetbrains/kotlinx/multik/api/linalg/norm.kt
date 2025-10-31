/*
 * Copyright 2020-2022 JetBrains s.r.o. Use of this source code is governed by the Apache 2.0 license.
 */

package org.jetbrains.kotlinx.multik.api.linalg

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.operations.stack
import kotlin.jvm.JvmName

/**
 * Returns norm of float vector
 */
@JvmName("normFV")
public fun LinAlg.norm(mat: MultiArray<Float, D1>, norm: Norm = Norm.Fro): Float =
    this.linAlgEx.normF(mk.stack(mat, mk.zeros(mat.size)), norm)

/**
 * Returns norm of complex float vector
 */
@JvmName("normCFV")
public fun LinAlg.norm(mat: MultiArray<ComplexFloat, D1>, norm: Norm = Norm.Fro): Float =
    this.linAlgEx.normCF(mk.stack(mat, mk.zeros(mat.size)), norm)

/**
 * Returns norm of float matrix
 */
@JvmName("normF")
public fun LinAlg.norm(mat: MultiArray<Float, D2>, norm: Norm = Norm.Fro): Float = this.linAlgEx.normF(mat, norm)

/**
 * Returns norm of complex float matrix
 */
@JvmName("normCF")
public fun LinAlg.norm(mat: MultiArray<ComplexFloat, D2>, norm: Norm = Norm.Fro): Float = this.linAlgEx.normCF(mat, norm)

/**
 * Returns norm of double vector
 */
@JvmName("normDV")
public fun LinAlg.norm(mat: MultiArray<Double, D1>, norm: Norm = Norm.Fro): Double =
    this.linAlgEx.norm(mk.stack(mat, mk.zeros(mat.size)), norm)

/**
 * Returns norm of complex double vector
 */
@JvmName("normCDV")
public fun LinAlg.norm(mat: MultiArray<ComplexDouble, D1>, norm: Norm = Norm.Fro): Double =
    this.linAlgEx.normCD(mk.stack(mat, mk.zeros(mat.size)), norm)

/**
 * Returns norm of double matrix
 */
@JvmName("normD")
public fun LinAlg.norm(mat: MultiArray<Double, D2>, norm: Norm = Norm.Fro): Double = this.linAlgEx.norm(mat, norm)

/**
 * Returns norm of complex double matrix
 */
@JvmName("normCD")
public fun LinAlg.norm(mat: MultiArray<ComplexDouble, D2>, norm: Norm = Norm.Fro): Double = this.linAlgEx.normCD(mat, norm)
